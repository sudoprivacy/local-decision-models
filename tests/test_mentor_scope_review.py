import json

import pytest

from ldm.mentor import joint_scope, nine_wire, scope_review

RAW = "打开筒灯，射灯先不动"
LAMPS = tuple(nine_wire.LAMPS)
VALID = {"意图": "现在操作", **dict.fromkeys(LAMPS, "保持"), "筒灯": "开"}
SOURCE = dict(
    executed=False, mode="advice", model=nine_wire.MODEL, purpose="operate", operation="named_power"
)


def complete(answer):
    def call(_system, text, schema, limit):
        assert json.loads(text) == {"原话": RAW, "房间灯具": list(LAMPS)}
        assert set(schema["required"]) == set(VALID) == set(schema["properties"])
        assert schema["additionalProperties"] is False and limit == 96
        return json.dumps(answer) if type(answer) is dict else answer

    return call


@pytest.mark.parametrize("text", ["", " ", False, "<|role|>", RAW + "\n", "灯" * 301])
def test_invalid_utterances_stop_before_model(text):
    with pytest.raises(ValueError, match="invalid_utterance"):
        scope_review.independent(text, complete=lambda *_: pytest.fail("unexpected inference"))


@pytest.mark.parametrize(
    "override",
    [{"意图": "暂缓"}, {"灯带2": "关"}, {"筒灯": "保持"}],
)
def test_review_rejects_non_immediate_mixed_and_empty(override):
    assert scope_review.independent(RAW, complete=complete(VALID | override)) is None


@pytest.mark.parametrize(
    "answer",
    [
        VALID | {"开关": "关"},
        VALID | {"筒灯": True},
        VALID | {"意图": "未知"},
        {k: v for k, v in VALID.items() if k != "射灯"},
        json.dumps(VALID)[:-1] + ', "射灯": "保持"}',
        "null",
    ],
)
def test_schema_is_checked_again_after_generation(answer):
    with pytest.raises(ValueError):
        scope_review.independent(RAW, complete=complete(answer))


def ballot():
    def choose(_rows):
        return [[int(code == "a+") for code in keys] for _, _, keys in questions], 1

    questions = joint_scope.questions(RAW, LAMPS, joint=True)
    return joint_scope.score(RAW, LAMPS, choose, joint=True)


@pytest.mark.parametrize(
    "change",
    [dict(purpose="rule"), dict(model="other"), dict(mode="write"), dict(executed=0), dict(operation="")],
)
def test_invalid_purpose_cannot_be_rescued(change):
    result = scope_review.compare(
        RAW, ballot(), purpose=lambda *_: SOURCE | change, complete=lambda *_: pytest.fail("unnecessary")
    )
    assert not any(result.values())


@pytest.mark.parametrize(
    "operation,override,coarse,named",
    [
        ("named_power", {}, True, True),
        ("unsupported", {}, True, False),
        ("named_power", {"灯带2": "开"}, False, False),
    ],
)
def test_comparison_only_returns_agreement_metrics(operation, override, coarse, named):
    def purpose(schema, obs, raw):
        assert (schema, obs, raw) == ("request.purpose", {}, RAW)
        return SOURCE | {"operation": operation}

    assert scope_review.compare(RAW, ballot(), purpose=purpose, complete=complete(VALID | override)) == {
        "coarse_agreement": coarse,
        "named_agreement": named,
    }
