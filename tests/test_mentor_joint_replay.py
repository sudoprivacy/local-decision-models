"""The preview comparison must retain the real routing and review vetoes."""

import json

import pytest

from ldm.mentor import joint_preserve, joint_replay, nine_wire

TEXT = "灯带2开起来，灯带1不用调"
GOALS = {"灯带2": "on", "灯带1": "preserve"}
BASELINE = {
    "实物写入": False,
    "云端调用": False,
    "结果": "unconfirmed_roles",
    "路径": "本地 9B → 本地 30B 对照",
    "计划": None,
    "9B": {"动作": "clarify", "待确认目标": "灯带2", "候选": None},
}


def measure():
    def score(rows):
        assert all(s["用户原话"] == TEXT and "gold" not in q for s, q in rows)
        assert rows[0][0]["两盏灯"] == rows[1][0]["两盏灯"][::-1]
        keys = joint_preserve.questions(TEXT, tuple(nine_wire.LAMPS))
        return [[int(c == "=+") for c in choices] for _, _, choices in keys], 15

    return joint_replay.measure(TEXT, score)


def independent(text):
    assert text == TEXT
    return {
        "when": True,
        "inventory": True,
        "roles": True,
        "named": {"灯带2": "打开", "灯带1": "保持", "其余要求": "无"},
        "alias": {"步骤": [{"设备": "灯带2", "动作": "on", "值": None}], "保持原状": ["灯带1"]},
        "power": {"target": "灯带2", "power": True},
    }


def evaluate(
    record,
    *,
    operation="primary_on",
    purpose="operate",
    target="色温灯3",
    action="clarify",
    entry="delegate",
    evidence=None,
    context="普通",
    timing="默认",
    companion="原样",
    coverage="保留",
):
    def score(schema, obs, raw):
        assert raw == TEXT
        result = dict(mode="advice", model=nine_wire.MODEL, inference_ms=2, executed=False)
        if schema == "scene.catalog":
            return dict(result, action=entry)
        if schema == "room.lamp_goals":
            return dict(result, observed_at=obs["observed_at"], action=action, target=target)
        if schema == "request.purpose":
            return dict(result, purpose=purpose, operation=operation)
        assert schema == "lamp.observation"
        # The legacy questions would assign an action to the untouched lamp too.
        return dict(result, lamp_name=obs["lamp_name"], power_before=obs["power"], model_action="turn_on")

    def complete(prompt, source, schema, limit):
        if "时间" in schema["required"]:
            return json.dumps({"时间": "无", "时机": timing})
        (field,) = schema["required"]
        if field == "对灯带1的要求":
            return json.dumps({field: companion})
        assert field == "类别"
        options = schema["properties"][field]["enum"]
        return json.dumps({field: context if "普通" in options else coverage})

    return joint_replay.trial(
        TEXT,
        record,
        score=score,
        review=lambda raw: independent(raw) | (evidence or {}),
        complete=complete,
        baseline=BASELINE,
    )


def test_raw_and_alias_agreement_can_resolve_only_a_clarification():
    record = json.loads(json.dumps(measure()))
    assert joint_replay.recover(TEXT, record) == GOALS
    assert evaluate(record) == evaluate(record, operation="named_power") == GOALS
    with pytest.raises(ValueError, match="mismatched_ballot"):
        joint_replay.recover(TEXT + "。", record)


@pytest.mark.parametrize(
    "update",
    [
        {"executed": 0},
        {"synthetic_preview": 1},
        {"model": "other"},
        {"request_id": "extra"},
        {"schema": "dispatch"},
        {"digest": "old"},
        {"inference_ms": False},
        {"votes": ["=+"]},
        {"votes": ["=+", "yes"]},
        {"votes": [[], None]},
    ],
)
def test_reject_invalid_records(update):
    with pytest.raises(ValueError):
        evaluate(measure() | update)


@pytest.mark.parametrize(
    "options",
    [
        {"entry": "help_request"},
        {"action": "turn_on"},
        {"action": "future_rule"},
        {"action": "keep"},
        {"target": "色温灯1"},
        {"target": "色温灯4"},
        {"purpose": "explain"},
        {"operation": "primary_off"},
        {"operation": "brightness"},
        {"evidence": {"inventory": False}},
        {"evidence": {"alias": {}}},
        {"evidence": {"roles": False}},
        {"evidence": {"named": {}}},
        {"context": "范围"},
        {"timing": "另有要求"},
        {"companion": "要开"},
        {"coverage": "其他"},
    ],
)
def test_veto_survives_joint_comparison(options):
    assert evaluate(measure(), **options) is None


@pytest.mark.parametrize("votes", [["=+", "+="], [None, "=+"], ["stop", "stop"]])
def test_abstention_requires_no_more_calls(votes):
    def unexpected(*args):
        pytest.fail("abstention must stop immediately")

    assert (
        joint_replay.trial(
            TEXT,
            measure() | {"votes": votes},
            score=unexpected,
            review=unexpected,
            complete=unexpected,
            baseline=BASELINE,
        )
        is None
    )


@pytest.mark.parametrize(
    "update",
    [
        {"结果": "unknown_location"},
        {"结果": "unverified_plan"},
        {"结果": "power_scope"},
        {"实物写入": 0},
        {"云端调用": True},
        {"冲突": "non_action"},
        {"路径": "停止"},
        {"计划": {"步骤": [], "保持原状": ["灯带2"]}},
        {"9B": BASELINE["9B"] | {"动作": "keep"}},
        {"9B": BASELINE["9B"] | {"待确认目标": "灯带1"}},
    ],
)
def test_other_outcomes_cannot_be_reopened(update):
    def unexpected(*args):
        pytest.fail("no repeat or review on an ineligible result")

    assert (
        joint_replay.trial(
            TEXT,
            measure(),
            baseline=BASELINE | update,
            score=unexpected,
            review=unexpected,
            complete=unexpected,
        )
        is None
    )
