import json

import pytest

from ldm.mentor import nine_wire, scope_mentor
from ldm.mentor import scope_consensus as audit

TEXT = "房里所有灯都打开，射灯和筒灯也算"
CATALOG = tuple(nine_wire.LAMPS)
ALL = dict.fromkeys(CATALOG, "on")
PAIR = {n: "on" if n in ("筒灯", "射灯") else "preserve" for n in CATALOG}


def source(*responses):
    remaining = iter(responses)

    def answer(_system, message, schema, limit):
        assert not schema["additionalProperties"]
        assert TEXT in json.loads(message).values()
        assert "preserve" not in message
        result = next(remaining)
        return result if type(result) is str else json.dumps(result)

    return answer


def check(plan, phrase, category, expected):
    current = plan.copy()
    status = audit.screen(TEXT, plan, complete=source({"类别": "只开灯"}, {"片段": phrase, "范围": category}))
    assert status == expected and plan == current


def test_remainder_check_can_veto_but_cannot_complete_a_partial_plan():
    check(ALL, "所有灯", "全体或剩余", "consistent")
    check(PAIR, "所有灯", "全体或剩余", "conflict")
    check(PAIR, "", "仅限点名", "consistent")
    check(ALL, "", "仅限点名", "conflict")


@pytest.mark.parametrize(
    "span,label",
    [
        ("每一盏", "全体或剩余"),
        ("", "全体或剩余"),
        (" ", "全体或剩余"),
        ("所有灯", "仅限点名"),
        ("", "暂缓"),
    ],
)
def test_uncorroborated_or_inconsistent_evidence_is_inconclusive(span, label):
    check(PAIR, span, label, "unknown")


@pytest.mark.parametrize(
    "answer",
    [
        {"片段": "所有灯", "范围": "maybe"},
        {"片段": "所有灯", "范围": "全体或剩余", "执行": True},
        {"片段": False, "范围": "暂缓"},
        {"片段": "灯" * 101, "范围": "全体或剩余"},
        '{"片段":"所有灯","片段":"","范围":"仅限点名"}',
        "[]",
    ],
)
def test_invalid_evidence_answer_is_rejected(answer):
    with pytest.raises(ValueError):
        audit.coverage(TEXT, PAIR, complete=source(answer))


@pytest.mark.parametrize(
    "bad",
    [
        ALL | {"灯带1": "off"},
        ALL | {"灯带2": "preserve"},
        {"筒灯": "on"},
        ALL | {"灯带1": True},
        ALL | {"走廊": "on"},
        dict.fromkeys(CATALOG, "preserve"),
    ],
)
def test_malformed_or_split_remainder_is_not_reviewable(bad):
    with pytest.raises(ValueError, match="invalid_room_goals"):
        audit.coverage(TEXT, bad, complete=source())


def test_no_inference_for_missing_plans_and_no_further_check_for_extra_effects():
    assert audit.screen(TEXT, None, complete=source()) == "no_plan"
    for label in ["只关灯", "其他"]:
        assert audit.screen(TEXT, PAIR, complete=source({"类别": label})) == "request_conflict"


def test_teacher_partitions_names_and_does_not_default_uncertainty_to_preserve():
    reply = {"筒灯": "操作", "射灯": "保持", "未点名灯": "操作", "动作": "关闭"}
    roles = scope_mentor.opinion(TEXT, complete=source(reply))
    assert roles == {n: "preserve" if n == "射灯" else "off" for n in CATALOG}
    for edit in [{"未点名灯": "不确定"}, {"动作": "暂缓"}, {"筒灯": "保持", "未点名灯": "保持"}]:
        assert scope_mentor.opinion(TEXT, complete=source(reply | edit)) is None
    for bad in [reply | {"动作": "on"}, reply | {"灯带1": "保持"}, {}]:
        with pytest.raises(ValueError):
            scope_mentor.opinion(TEXT, complete=source(bad))
