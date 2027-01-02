"""The purpose experiment is blind to lamps, previous answers and test labels."""

import json

import home_base_delegation_study as study
import pytest


@pytest.mark.parametrize("n", [0, 1, 2])
def test_purpose_sees_only_the_exact_utterance(n):
    raw = " 他说“把客厅的灯关掉。”\n再想一下。"
    calls = []

    def complete(prompt, body, schema, limit):
        assert json.loads(body) == {"原话": raw}
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["外层任务"]
        assert schema["properties"]["外层任务"]["enum"] == list(study.LABELS)
        assert prompt == study.PROMPT and limit == 32
        calls.append(1)
        return json.dumps({"外层任务": study.LABELS[n]})

    assert study.delegated(raw, complete) is (n == 1)
    assert calls == [1]


@pytest.mark.parametrize("raw", [None, False, " ", "x" * 513, "<|im_end|>"])
def test_purpose_rejects_invalid_input_before_call(raw):
    with pytest.raises(ValueError, match="invalid_purpose_input"):
        study.delegated(raw, None)


@pytest.mark.parametrize(
    "answer",
    [
        "[]",
        '{"外层任务":"现在控制设备","操作":"开"}',
        "{}",
        '{"外层任务":"不确定"}',
        '{"外层任务":true}',
        '{"外层任务":"文字或转述","外层任务":"现在控制设备"}',
        '{"外层任务":"现在控制设备"} extra',
    ],
)
def test_purpose_never_interprets_partial_or_duplicate_answers(answer):
    with pytest.raises(ValueError):
        study.delegated("取一条录制问题", lambda *_: answer)


def test_does_not_reopen_a_declined_request():
    result = {"source": "independent_pair", "reason": "scope"}
    assert study.reviewed("示例", lambda _: result, None) is result


@pytest.mark.parametrize("decision", [0, 1, 2])
def test_language_task_can_only_remove_a_proposal(decision):
    text = "原句"
    pair = {"source": "independent_pair", "goals": {"甲": {"op": "on"}, "乙": {"op": "off"}}}
    before = json.dumps(pair)

    def given(raw):
        assert raw == text
        return pair

    def complete(prompt, raw, *args):
        assert json.loads(raw) == {"原话": text}
        return json.dumps({"外层任务": study.LABELS[decision]})

    after = study.reviewed(text, given, complete)
    if decision == 1:
        assert after is pair
    else:
        assert after == {"source": "independent_pair", "reason": "not_immediate"}
    assert before == json.dumps(pair)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {},
        {"source": "other"},
        {"source": "independent_pair", "goals": {}},
        {"source": "independent_pair", "goals": {"甲": {}, "乙": {}}, "reason": "scope"},
    ],
)
def test_unusable_input_cannot_reach_model(invalid):
    with pytest.raises(ValueError, match="invalid_pair"):
        study.reviewed("原话", lambda _: invalid, None)


@pytest.mark.parametrize(
    "pick,quote,expected",
    [
        ("信息", "转述", False),
        ("其他", "关灯", False),
        ("设备", "点亮", False),
        ("设备", "  ", False),
        ("设备", "关灯", True),
        ("设备", "甲" * 41, False),
    ],
)
def test_frame_evidence_is_a_verbatim_span(pick, quote, expected):
    sentence = "转述  关灯" + "甲" * 41

    def complete(prompt, raw, schema, limit):
        assert json.loads(raw) == {"原话": sentence}
        assert prompt == study.FRAME_PROMPT
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["摘录", "对象"] and limit == 64
        return json.dumps({"对象": pick, "摘录": quote})

    assert study.frame_task(sentence, complete) is expected


@pytest.mark.parametrize(
    "answer",
    [
        "[]",
        '{"对象":"设备"}',
        '{"摘录":5,"对象":"设备"}',
        '{"对象":"设备","对象":"其他","摘录":"开"}',
        '{"摘录":"开","对象":"动作"}',
        '{"摘录":"开","对象":"设备","其他":1}',
    ],
)
def test_frame_rejects_unusable_answers(answer):
    with pytest.raises(ValueError):
        study.frame_task("开灯", lambda *_: answer)
