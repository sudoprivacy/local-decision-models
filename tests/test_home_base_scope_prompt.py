"""No model, gateway, transport or employee records are used in these tests."""

from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as home


@pytest.fixture
def exp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scope_prompt_replay

    return home_base_scope_prompt_replay


@pytest.fixture
def room():
    lamps = tuple(home.Device(n, "lamp") for n in ("壁灯1", "壁灯12", "地灯"))
    return home.Room("阅读角", lamps + (home.Device("遮光帘", "curtain"),))


def scores(batch, choices):
    return [[int(c == pick) for c in row["codes"]] for row, pick in zip(batch, choices, strict=True)]


@pytest.mark.parametrize(
    "text,count",
    [
        ("把所有灯关掉", 0),
        ("壁灯12开一下，壁灯12", 1),
        ("壁灯12和壁灯1一起关掉", 2),
        ("把地灯和遮光帘打开", 1),
        ("把壁灯12、壁灯1和地灯都关掉", 3),
    ],
)
def test_scope_only_changes_question(exp, room, text, count):
    rows = exp.study.questions(room, text)
    assert rows[0] == exp.turn.questions(room, text)[-1]
    for row in rows:
        assert row["codes"] == rows[0]["codes"]
        assert row["state"] == rows[0]["state"]
        assert row["state"]["用户原话"] == text
        assert row["question"]["options"] == rows[0]["question"]["options"]
    assert rows[1]["question"]["question"].endswith(exp.study.SCOPE)
    assert rows[2]["question"]["question"].endswith(
        f"共登记3盏灯，原话点名{count}盏，另有{3 - count}盏未点名。"
    )
    assert "地灯" not in rows[2]["question"]["question"]
    rows[1]["question"]["options"].clear()
    assert rows[0]["question"]["options"]


def test_reconstruct_all_review_votes_and_reject_forgery(exp, room):
    text = "把壁灯1和地灯都关上"
    rows = exp.study.questions(room, text)
    picks = ["room_now", "named_now", "named_now"]
    result = exp.study.probe(room, text, lambda qs: (scores(rows, picks), 5.25))
    assert exp.study.checked_choices(room, text, result) == dict(zip(exp.study.ARMS, picks, strict=True))
    with pytest.raises(ValueError):
        exp.study.checked_choices(room, text + "。", result)
    for invalid in (None, {}, dict(result, votes=[]), dict(result, h="bad")):
        with pytest.raises(ValueError):
            exp.study.checked_choices(room, text, invalid)
    result["votes"][0][0] = picks[1]
    with pytest.raises(ValueError, match="inconsistent"):
        exp.study.checked_choices(room, text, result)


@pytest.mark.parametrize("arm", ["original", "counts", "scope"])
@pytest.mark.parametrize(
    "text,labels,route",
    [
        ("把灯全部熄灭", ["all_off", "room_now"], "write"),
        ("把地灯开一下", ["one", "on", "named_now"], "write"),
        ("壁灯1开，壁灯12不改", ["one", "on", "preserve", "named_now"], "write"),
        ("关壁灯1和壁灯12", ["pair", "off", "off", "room_now"], "stop"),
        ("除地灯都开", ["others/on", "preserve", "except_now"], "write"),
        ("地灯打开了吗", ["read", "status", "observe"], "read"),
        ("过会再关地灯", ["one", "off", "defer"], "mentor"),
    ],
)
def test_single_batch_and_unchanged_conflict_rules(exp, room, arm, text, labels, route):
    batch = exp.questions(room, text, arm)
    assert batch[:-1] == exp.turn.questions(room, text)[:-1]
    calls = []

    def score(queries):
        calls.append(queries)
        assert queries == [(r["state"], r["question"]) for r in batch]
        assert all(s["用户原话"] == text and "gold" not in q for s, q in queries)
        return scores(batch, labels), 32.125

    result = exp.probe(room, text, arm, score)
    assert len(calls) == 1
    decision = exp.checked_decision(room, text, arm, result)
    assert decision == exp.turn.resolve(room, text, labels)
    assert decision.route == route
    if "preserve" in labels:
        assert len(decision.preserve) == 1
        assert not set(decision.preserve).intersection(name for name, _ in decision.steps)


def test_cannot_switch_evidence_or_catalog(exp, room):
    text = "把地灯开一下"
    rows = exp.questions(room, text, "counts")
    stored = exp.probe(room, text, "counts", lambda _: (scores(rows, ["one", "on", "named_now"]), 9))
    for part, attr, value in [
        ("route", "ms", 8),
        ("review", "h", "x"),
        ("review", "votes", []),
        ("route", "votes", [[None, [1.0]]]),
        ("review", "votes", [["hold", stored["review"]["votes"][0][1]]]),
    ]:
        changed = deepcopy(stored)
        changed[part][attr] = value
        with pytest.raises(ValueError):
            exp.checked_decision(room, text, "counts", changed)
    other = home.Room(room.name, room.devices + (home.Device("檐下灯", "lamp"),))
    with pytest.raises(ValueError):
        exp.checked_decision(other, text, "counts", stored)
    with pytest.raises(ValueError):
        exp.checked_decision(room, text, "original", stored)
    with pytest.raises(ValueError):
        exp.checked_decision(room, text, "original", dict(stored, arm="original"))
    with pytest.raises(ValueError):
        exp.questions(room, text, "unknown")


def test_mutation_and_bad_score_rejected(exp, room):
    text = "把地灯关上"

    def mutate(queries):
        queries[-1][1]["question"] += "动手"
        return [], 1

    with pytest.raises(ValueError, match="input_changed"):
        exp.probe(room, text, "scope", mutate)
    rows = exp.questions(room, text, "counts")
    vectors = scores(rows, ["one", "off", "named_now"])
    for invalid in (vectors[:-1], vectors + vectors[-1:], vectors[:-1] + [[float("nan")] * 6]):
        with pytest.raises(ValueError):
            exp.probe(room, text, "counts", lambda _: (invalid, 2))
    vectors[-1][:2] = [0.5, 0.5]
    tied = exp.probe(room, text, "counts", lambda _: (vectors, 1))
    assert exp.checked_decision(room, text, "counts", tied) == home.Decision("stop")


@pytest.mark.parametrize("text", ["地灯打开，壁灯1不动", "壁灯1不动，地灯打开", "壁灯12和壁灯1都关闭"])
def test_focus_uses_mention_order_without_changing_other_questions(exp, room, text):
    counts = exp.questions(room, text, "counts")
    focus = exp.questions(room, text, "focus")
    assert focus[0] == counts[0] and focus[-1] == counts[-1]
    refs = home._references(room, text)
    for i, ref in enumerate(refs, 1):
        assert focus[i]["state"]["指定对象"] == ref.name
        assert focus[i]["state"] == counts[i]["state"]
        assert focus[i]["codes"] == counts[i]["codes"]
        assert focus[i]["question"]["options"] == counts[i]["question"]["options"]
        assert f"第{i}个提到" in focus[i]["question"]["question"]
    result = exp.probe(room, text, "focus", lambda _: (scores(focus, ["one", "on", "on", "named_now"]), 7))
    assert exp.checked_decision(room, text, "focus", result).route == "stop"
    with pytest.raises(ValueError):
        exp.checked_decision(room, text, "counts", dict(result, arm="counts"))


@pytest.mark.parametrize("text", ["开灯", "打开地灯", "地灯和遮光帘打开", "打开地灯、壁灯1和壁灯12"])
def test_focus_requires_exactly_two_lamps_before_scoring(exp, room, text):
    with pytest.raises(ValueError, match="expected_two_lamps"):
        exp.probe(room, text, "focus", lambda _: pytest.fail("must not score"))
