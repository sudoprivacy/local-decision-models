"""Score replay of numeric choices. No model, employee account or hardware."""

from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h

ROOM = h.Room("房间", (h.Device("小灯", "lamp"), h.Device("灯带2", "lamp"), h.Device("顶灯", "lamp")))


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_spoken_percent

    return home_base_spoken_percent


def scored(m, batch, codes):
    vectors = [[float(choice == code) for choice in q["codes"]] for code, q in zip(codes, batch, strict=True)]
    return m.score_batch(batch, lambda _: (vectors, 3.2), turn_review=True)


@pytest.mark.parametrize(
    "value,pct",
    [("百分之一", 1), ("百分之十七", 17), ("百分之一百", 100), ("六成", 60), ("两成", 20), ("十成", 100)],
)
def test_options_preserve_every_state_and_do_not_change_default(m, value, pct):
    text = f"灯带2亮度调到{value}，关掉小灯"
    original = m.turn.questions(ROOM, text)
    arms = m.questions(ROOM, text)
    assert arms["original"] == original
    for old, opt, num in zip(original, arms["options"], arms["digits"], strict=True):
        assert opt["state"] == old["state"]
        assert opt["state"]["用户原话"] == text
        assert num["state"]["用户原话"] == text.replace(value, f"{pct}%")
        assert opt["codes"] == num["codes"]
        assert opt["question"] == num["question"]
    assert f"brightness:{pct}" in arms["options"][1]["codes"]
    assert f"brightness:{pct}" not in original[1]["codes"]
    assert m.turn.questions(ROOM, text) == original


@pytest.mark.parametrize(
    "value",
    [
        "百分之零",
        "百分之六十点五",
        "百分之六十多",
        "百分之六十万",
        "百分之一百一",
        "百分之-60",
        "百分之六十%",
        "百分之六十到七十",
        "百分之六十或七成",
        "五成半",
        "六成五",
        "约六成",
        "六成左右",
        "六成亮度左右",
        "五到六成",
        "五至六成",
        "五～六成",
        "六成或七",
        "七八成",
        "六成到八成",
        "60%和六成",
        "六成，色温4000K",
        "六成，再调到一半",
        "六成，百分之",
        "一半",
        "百分之六十/七十",
        "半开",
        "六成，灯带2到六成",
    ],
)
def test_ambiguous_and_mixed_inputs_outside_experiment(m, value):
    with pytest.raises(ValueError):
        m.questions(ROOM, f"小灯亮度调到{value}")


def test_exclude_names_and_foreign_mentions(m):
    assert "brightness:65" in m.questions(ROOM, "小灯调至百分之六十五")["options"][1]["codes"]
    room = h.Room("屋", (h.Device("六成灯", "lamp"), h.Device("窗帘", "curtain")))
    with pytest.raises(ValueError):
        m.questions(room, "打开六成灯")
    assert "brightness:40" in m.questions(room, "六成灯调到四成")["options"][1]["codes"]
    with pytest.raises(ValueError):
        m.questions(room, "窗帘开到六成")
    with pytest.raises(ValueError):
        m.questions(ROOM, "调成六成亮度，小灯")
    overlap = h.Room("屋", (h.Device("小灯", "lamp"), h.Device("60%亮", "lamp")))
    with pytest.raises(ValueError, match="changed_references"):
        m.questions(overlap, "小灯调到六成亮")


@pytest.mark.parametrize(
    "first,second,covered",
    [
        ("brightness:60", "off", True),
        ("on", "off", False),
        ("off", "brightness:60", False),
        ("brightness:60", "brightness:60", False),
    ],
)
def test_a_number_cannot_be_dropped_or_transferred(m, first, second, covered):
    text = "灯带2调到百分之六十，关掉小灯"
    batch = m.questions(ROOM, text)["options"]
    result = scored(m, batch, ["pair", first, second, "named_now"])
    draft, ok = m.checked(ROOM, text, "options", result)
    assert draft.steps == (("灯带2", first), ("小灯", second))
    assert ok is covered


def test_original_cannot_pass_on_instead_of_brightness(m):
    text = "小灯设成六成亮"
    batch = m.questions(ROOM, text)["original"]
    draft, ok = m.checked(ROOM, text, "original", scored(m, batch, ["one", "on", "named_now"]))
    assert draft.route == "write" and not ok


@pytest.mark.parametrize("goal,review,expected", [("mentor", "defer", "mentor"), ("stop", "hold", "stop")])
def test_annotated_option_does_not_force_a_write(m, goal, review, expected):
    text = "如果小灯亮度设为六成"
    batch = m.questions(ROOM, text)["options"]
    draft, ok = m.checked(ROOM, text, "options", scored(m, batch, [goal, "stop", review]))
    assert draft == h.Decision(expected) and ok


def test_evidence_bound_to_original_text_and_arm(m):
    text = "小灯设为六成"
    batch = m.questions(ROOM, text)["options"]
    trace = scored(m, batch, ["one", "brightness:60", "named_now"])
    for arm, variant in [("digits", text), ("original", text), ("options", text + "。"), ("unknown", text)]:
        with pytest.raises(ValueError):
            m.checked(ROOM, variant, arm, trace)
    damaged = deepcopy(trace)
    damaged["votes"][1][0] = "off"
    with pytest.raises(ValueError, match="changed_percent_study"):
        m.checked(ROOM, text, "options", damaged)
