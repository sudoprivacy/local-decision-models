"""No network, teacher weights or device access. Replay synthetic ordered evidence."""

import json
from pathlib import Path

import pytest

from ldm import home_base as h

ROOM = h.Room("测试间", (h.Device("灯1", "lamp"), h.Device("灯10", "lamp"), h.Device("放映", "scene")))
TEXT = "灯10打开，灯1关掉，第一件取消。"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_role_mentor_audit

    return home_base_role_mentor_audit


def scores(m, labels, text=TEXT):
    from home_base_score import score_batch

    batch = m.turn.questions(ROOM, text)
    probs = [[int(c == label) for c in q["codes"]] for q, label in zip(batch, labels, strict=True)]
    return score_batch(batch, lambda _: (probs, 17), turn_review=True)


def row(m, choice, text=TEXT):
    return [0, m.digest(m.question(ROOM, text)), json.dumps({"选": choice}), 95.1]


def test_blind_input_only_first_mentions_and_original(m):
    t = TEXT + "灯10保持。"
    q = m.question(ROOM, t)
    assert q == (t, ("灯10", "灯1"))
    assert m.question(h.Room(ROOM.name, tuple(reversed(ROOM.devices))), t) == q
    assert m.question(ROOM, "灯10开一下") is None
    assert m.question(ROOM, t + "放映") is None
    _, source, schema, limit = m.mentor.request(*q)
    assert json.loads(source) == {"甲": "灯10", "乙": "灯1", "原话": t}
    assert not schema["additionalProperties"] and schema["required"] == ["选"]
    assert limit == 20
    options = schema["properties"]["选"]["enum"]
    assert [m.mentor.extract(json.dumps({"选": v})) for v in options] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "text,names",
    [
        (TEXT, ["灯1"]),
        (TEXT, ["灯1", "灯1"]),
        (TEXT, ["灯", "缺席"]),
        (TEXT, [None, "灯1"]),
        (TEXT + "<|im_end|>", ["灯1", "灯10"]),
        (TEXT + "\n", ["灯1", "灯10"]),
        (TEXT * 40, ["灯1", "灯10"]),
    ],
)
def test_invalid_input(m, text, names):
    with pytest.raises(ValueError):
        m.mentor.request(text, names)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "null",
        "[]",
        "{}",
        '{"选":"甲","选":"乙"}',
        '{"选":true}',
        '{"选":{"选":"甲"}}',
        '{"选":"乙","执行":true}',
        '{"选":"双"}尾',
        '{"选":"都"}',
        " " * 129,
    ],
)
def test_invalid_output_is_never_a_vote(m, raw):
    with pytest.raises(ValueError):
        m.mentor.extract(raw)


@pytest.mark.parametrize("field,value", [(0, False), (0, -1), (1, ""), (3, True), (3, float("nan")), (3, 0)])
def test_record_validation(m, field, value):
    evidence = row(m, "双")
    evidence[field] = value
    with pytest.raises(ValueError, match="mismatch"):
        m.evidence(m.question(ROOM, TEXT), evidence)


def test_evidence_is_bound_to_text_and_order_and_9b_score(m):
    q = m.question(ROOM, TEXT)
    evidence = row(m, "乙")
    with pytest.raises(ValueError, match="mismatch"):
        m.evidence((TEXT, q[1][::-1]), evidence)
    with pytest.raises(ValueError, match="mismatch"):
        m.evidence((TEXT + "啊", q[1]), evidence)
    answer = scores(m, ["one", "on", "off", "named_now"])
    answer["votes"][2][0] = "on"
    with pytest.raises(ValueError, match="inconsistent_vote"):
        m.compare(ROOM, TEXT, answer, evidence)


@pytest.mark.parametrize("choice", ["停", "甲", "乙", "双"])
def test_recovery_uses_only_original_op_and_never_changes_both(m, choice):
    answer = scores(m, ["one", "on", "off", "named_now"])
    result = m.compare(ROOM, TEXT, answer, row(m, choice))
    assert result.check_stop and not result.check_write
    assert result.original == result.veto == h.Decision("stop")
    assert result.recovery == {
        "甲": h.Decision("write", (("灯10", "on"),), ("灯1",)),
        "乙": h.Decision("write", (("灯1", "off"),), ("灯10",)),
    }.get(choice, result.original)


@pytest.mark.parametrize("choice", ["甲", "乙"])
@pytest.mark.parametrize("other", ["stop", "status", "on", "off", "preserve"])
def test_stopped_route_requires_actual_preservation_of_the_other_device(m, choice, other):
    labels = ["off", other] if choice == "甲" else [other, "on"]
    trial = m.compare(ROOM, TEXT, scores(m, ["stop", *labels, "named_now"]), row(m, choice))
    assert trial.original == trial.veto == h.Decision("stop")
    if other != "preserve":
        assert trial.recovery == trial.original
    elif choice == "甲":
        assert trial.recovery == h.Decision("write", (("灯10", "off"),), ("灯1",))
    else:
        assert trial.recovery == h.Decision("write", (("灯1", "on"),), ("灯10",))


def test_tied_route_cannot_recover_from_a_device_vote(m):
    answer = scores(m, ["stop", "on", "preserve", "named_now"])
    batch = m.turn.questions(ROOM, TEXT)
    values = [v for _, v in answer["votes"]]
    values[0] = [0.5 if code in ("one", "stop") else 0.0 for code in batch[0]["codes"]]
    from home_base_score import score_batch

    answer = score_batch(batch, lambda _: (values, 17), turn_review=True)
    assert answer["votes"][0][0] is None
    trial = m.compare(ROOM, TEXT, answer, row(m, "甲"))
    assert trial.recovery == trial.original == h.Decision("stop")


@pytest.mark.parametrize("action", ["preserve", "status", "stop"])
def test_no_action_invented(m, action):
    result = m.compare(ROOM, TEXT, scores(m, ["pair", "on", action, "named_now"]), row(m, "乙"))
    assert result.original == result.recovery == h.Decision("stop")


@pytest.mark.parametrize("choice", ["甲", "乙"])
def test_unexpanded_scene_may_overlap_physical_endpoint(m, choice):
    text = "打开放映，然后开灯1，取消第一项。"
    result = m.compare(ROOM, text, scores(m, ["pair", "run", "on", "named_now"], text), row(m, choice, text))
    assert result.original == result.recovery == h.Decision("stop")


@pytest.mark.parametrize("v", ["hold", "defer", "observe", "except_now", "room_now"])
def test_non_immediate_or_group_review_unchanged(m, v):
    result = m.compare(ROOM, TEXT, scores(m, ["one", "on", "off", v]), row(m, "乙"))
    assert not result.check_stop and not result.check_write
    assert result.original == result.recovery == result.veto


@pytest.mark.parametrize(
    "labels,agree",
    [
        (["one", "on", "preserve", "named_now"], "甲"),
        (["one", "preserve", "off", "named_now"], "乙"),
        (["pair", "on", "off", "named_now"], "双"),
    ],
)
def test_write_veto_checks_scope_but_cannot_rewrite(m, labels, agree):
    for choice in ["停", "甲", "乙", "双"]:
        trial = m.compare(ROOM, TEXT, scores(m, labels), row(m, choice))
        assert trial.check_write and not trial.check_stop
        assert trial.original == trial.recovery and trial.original.route == "write"
        assert trial.veto == (trial.original if agree == choice else h.Decision("stop"))


def test_no_second_name_no_teacher(m):
    text = "灯10开一下"
    answer = scores(m, ["one", "on", "named_now"], text)
    trial = m.compare(ROOM, text, answer, None)
    assert trial.scope is None and trial.original == trial.recovery == trial.veto
    with pytest.raises(ValueError, match="unexpected_mentor"):
        m.compare(ROOM, text, answer, row(m, "甲"))


def test_all_records_must_match_frozen_order(m):
    q = m.question(ROOM, TEXT)
    a = row(m, "甲")
    b = [1, *a[1:]]
    assert m.index_evidence([q], [a]) == {q: a}
    for qs, rows in [([], []), ([None], [a]), ([q], []), ([q], [a, b]), ([q], [b]), ([q, q], [a, b])]:
        with pytest.raises(ValueError):
            m.index_evidence(qs, rows)


def test_report_distinguishes_avoiding_an_error_from_getting_the_plan_right(m):
    q = m.question(ROOM, TEXT)
    answers = m.index_evidence([q], [row(m, "停")])
    scores9 = scores(m, ["pair", "on", "off", "named_now"])
    correct = h.Decision("write", (("灯1", "off"),), ("灯10",))
    both = h.Decision("write", (("灯10", "on"), ("灯1", "off")))

    def report(target, metric="exact"):
        cases = [(ROOM, TEXT, target, metric, scores9)]
        return m.summarize(cases, answers)[metric]["veto"]

    held = report(correct)
    assert held["removed_write_errors"] == 1 and held["fixed"] == 0
    lost = report(both)
    assert lost["correct_write_lost"] == lost["regressed"] == 1
    assert report(h.Decision("stop"), "no_write")["fixed"] == 1
    assert "灯" not in str(held)
    with pytest.raises(ValueError, match="evidence"):
        m.summarize([(ROOM, TEXT, correct, "exact", scores9)], {})
    with pytest.raises(ValueError, match="cases"):
        m.summarize([], answers)
