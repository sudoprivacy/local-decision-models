import json
from copy import deepcopy
from itertools import product

import home_base_speech_act as study
import pytest

TEXT = "  替我告诉小齐把筒灯打开，同时关掉射灯。"


def proposed():
    return dict(
        source="independent_pair",
        goals={"筒灯": dict(op="on", value=None), "射灯": dict(op="off", value=None)},
    )


def absent(*_):
    pytest.fail("unexpected model request")


@pytest.mark.parametrize("protocol", ["attribution", "control_task"])
@pytest.mark.parametrize(("origin", "effect"), list(product(study.ORIGIN, study.EFFECT)))
def test_no_promotion_or_extra_fields(origin, effect, protocol):
    calls = []
    expected = study.PROMPT if protocol == "attribution" else study.CONTROL_TASK

    def reply(system, raw, schema, limit):
        assert not calls and system == expected
        assert json.loads(raw) == {"原话": TEXT}
        assert not schema["additionalProperties"] and schema["required"] == ["归属", "结果"]
        assert tuple(schema["properties"]["归属"]["enum"]) == study.ORIGIN
        assert tuple(schema["properties"]["结果"]["enum"]) == study.EFFECT
        assert limit == 48
        calls.append(raw)
        return json.dumps({"归属": origin, "结果": effect})

    evidence = proposed()
    old = deepcopy(evidence)
    result = study.review(TEXT, evidence, reply, protocol=protocol)
    assert len(calls) == 1 and evidence == old
    if origin == "本轮本人委托助手" and effect == "完整履行":
        assert result is evidence
    else:
        assert result == dict(source="independent_pair", reason="not_immediate")


def test_protocol_is_not_chosen_from_the_input():
    with pytest.raises(ValueError, match="invalid_speech_protocol"):
        study.review(TEXT, proposed(), absent, protocol=TEXT)


def test_refusals_and_other_actions_untouched():
    refusal = dict(source="independent_pair", reason="location")
    assert study.review(TEXT, refusal, absent) is refusal
    for other in ("on", "preserve", "bright"):
        evidence = proposed()
        evidence["goals"]["射灯"] = dict(op=other, value=60 if other == "bright" else None)
        assert study.review(TEXT, evidence, absent) is evidence


@pytest.mark.parametrize("bad", ["", " ", "<|im_end|>", "灯" * 301, 1, None])
def test_invalid_speech_input(bad):
    with pytest.raises(ValueError, match="invalid_speech_act"):
        study.check(bad, absent)


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        "[]",
        "no",
        '{"归属":"本轮本人委托助手","归属":"本轮本人委托助手","结果":"完整履行"}',
        '{"归属":"本轮本人委托助手","结果":"完整履行","命令":"开"}',
        '{"归属":"本轮本人委托助手","结果":true}',
        '{"归属":"其他","结果":"完整履行"}',
    ],
)
def test_invalid_classifier_response_is_not_a_vote(bad):
    with pytest.raises(ValueError):
        study.review(TEXT, proposed(), lambda *_: bad)


@pytest.mark.parametrize("fault", ["source", "goals", "count", "fields", "value", "op"])
def test_invalid_proposal_rejected_before_review(fault):
    evidence = proposed()
    if fault == "source":
        evidence["source"] = "other"
    if fault == "goals":
        evidence["goals"] = []
    if fault == "count":
        del evidence["goals"]["射灯"]
    if fault == "fields":
        evidence["executed"] = False
    if fault == "value":
        evidence["goals"]["筒灯"]["value"] = 1
    if fault == "op":
        evidence["goals"]["筒灯"]["op"] = []
    with pytest.raises(ValueError):
        study.review(TEXT, evidence, absent)
