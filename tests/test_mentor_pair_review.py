"""Exercise scope disagreement, wire separation and parameter binding without weights."""

import io
import json
import time

import pytest

from ldm.mentor import native_power as rpc
from ldm.mentor import pair_coverage as coverage
from ldm.mentor import pair_review as pair
from ldm.mentor.nine_wire import LAMPS
from ldm.mentor.power_review import SCOPE_REVIEW
from ldm.mentor.power_trial import Snapshot

TEXT = "打开灯带1，关闭射灯"
ORIGINAL = {
    "涉及设备": ["灯带1", "射灯"],
    "形式": "立即调整",
    "灯带1": "打开",
    "筒灯": "未提及",
    "射灯": "关闭",
    "灯带2": "未提及",
}


def review(
    text=TEXT,
    *,
    place="默认",
    edits=None,
    purpose="operate",
    ops=("on", "off"),
    value=False,
    order="没有时序词",
    error=None,
    effects=None,
    companion=coverage.POWER,
    speech="请求",
):
    def complete(prompt, source, schema, limit):
        assert json.loads(source)["原话"] == text
        if prompt == SCOPE_REVIEW:
            return json.dumps({"地点": place})
        if prompt == pair.ORDER_PROMPT:
            assert set(json.loads(source)) == {"原话"}
            return json.dumps({"时序判断": order})
        if prompt == coverage.SPEECH:
            assert set(json.loads(source)) == {"原话"}
            assert schema["properties"]["类别"]["enum"] == ["示例", "请求"]
            return json.dumps({"类别": speech})
        if prompt == coverage.OTHER_LAMP:
            assert set(json.loads(source)) == {"原话"}
            assert effects == coverage.LEVEL
            assert schema["properties"]["类别"]["enum"] == [coverage.KEEP, coverage.POWER, "不明"]
            return json.dumps({"类别": companion})
        if prompt == coverage.PROMPT:
            assert set(json.loads(source)) == {"原话"}
            assert schema["additionalProperties"] is False
            assert schema["required"] == ["类别"]
            assert schema["properties"]["类别"]["enum"] == [
                coverage.POWER,
                coverage.KEEP,
                coverage.LEVEL,
                coverage.OTHER,
            ]
            assert limit == 32
            return json.dumps({"类别": effects})
        assert prompt == pair.PROMPT + (coverage.PAIR_CLARIFICATION if effects is not None else "")
        assert json.loads(source)["登记灯具"] == list(LAMPS)
        return json.dumps(ORIGINAL | (edits or {}))

    def score(schema, frame, raw):
        assert (schema, frame, raw) == ("request.purpose", {}, text)
        return dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=1, purpose=purpose)

    def roles(payload):
        if error:
            raise ValueError(error)
        assert payload["local_review"] is True
        assert not any(n in payload["instruction"] for n in LAMPS)
        steps = [
            dict(target=t, action=a, value=payload["values"][0] if value and i == 0 else None)
            for i, (t, a) in enumerate(zip(payload["targets"], ops))
        ]
        return json.dumps(dict(request_id=payload["request_id"], steps=steps, preserve=[]))

    evaluate = pair.evaluate_complete if effects is not None else pair.evaluate
    return evaluate(text, score=score, roles=roles, complete=complete)


def test_names_values_and_two_directions_must_both_match():
    assert review()["goals"] == {"灯带1": dict(op="on", value=None), "射灯": dict(op="off", value=None)}
    bright = review("灯带1调到35%，射灯关掉", edits={"灯带1": "设亮度"}, ops=("bright", "off"), value=True)
    assert bright["goals"]["灯带1"] == dict(op="bright", value=35)
    assert "goals" not in review("10秒后打开灯带1，关闭射灯")
    assert "goals" not in review("把灯带1调到35%，关闭射灯")


def test_order_cannot_be_lost_even_when_both_roles_match():
    for order in ("明确时序词", None, 1, "unknown"):
        assert review("先开灯带1再关射灯", order=order)["reason"] == "order"
    assert (
        review(
            "灯带1调到35%，射灯调到50%",
            edits={"灯带1": "设亮度", "射灯": "设亮度"},
            ops=("bright", "bright"),
            value=True,
        )["reason"]
        == "incomplete"
    )


def test_unbound_role_is_an_abstention_but_model_failure_is_not():
    for reason in ("missing_literal", "conflicting_roles"):
        assert review(error=reason)["reason"] == "incomplete"
    with pytest.raises(ValueError, match="incomplete_answer"):
        review(error="incomplete_answer")


@pytest.mark.parametrize(
    "change",
    [
        dict(ops=("off", "on")),
        dict(ops=("on",)),
        dict(ops=("on", "on")),
        dict(edits={"涉及设备": ["灯带1", "射灯", "换气扇"]}),
        dict(edits={"涉及设备": ["灯带1", "灯带1"]}),
        dict(edits={"形式": "不能并行执行"}),
        dict(edits={"筒灯": "打开"}),
        dict(place="待核实"),
        dict(purpose="help"),
        dict(purpose="hold"),
        dict(purpose="rule"),
    ],
)
def test_partial_unrelated_or_inconsistent_requests_never_form_a_pair(change):
    outcome = review(**change)
    assert set(outcome) == {"source", "reason"}
    upgraded = review(effects=coverage.POWER, **change)
    assert set(upgraded) == {"source", "reason"}


def test_pair_envelope_not_interchangeable_with_blind_vote_or_single_lamp_proposal(monkeypatch):
    frame = Snapshot("private", "obs", time.time(), ((False, 70, 3500),) * 4, "room", True)
    req = rpc.packet(TEXT, frame, "b" * 32) | {"pair_only": True}
    seen = []
    expected = review()

    def evaluate(text):
        seen.append(text)
        return expected

    monkeypatch.setattr(pair, "evaluate_complete", evaluate)
    data = [req, req | {"review_only": True}, req | {"expected": "on"}, req | {"pair_only": 1}]
    sink = io.BytesIO()
    rpc.serve(io.BytesIO(b"".join(json.dumps(r).encode() + b"\n" for r in data)), sink)
    value, *others = map(json.loads, sink.getvalue().splitlines())
    assert others == [{"error": "unavailable"}] * 3
    assert seen == [TEXT] and value["review"] is None and value["executed"] is False
    assert value["binding"] == rpc._binding(req)
    assert value["evidence"] == expected
    with pytest.raises(ValueError):
        rpc.checked_reply(req, value, allowed=frozenset({("灯带1", True)}))


def test_wrong_scope_fails_before_model_access():
    for text in ("开灯带1", "开灯带1、筒灯和射灯"):
        with pytest.raises(ValueError):
            pair.evaluate(text, score=lambda *_: pytest.fail("no scoring allowed"))
        with pytest.raises(ValueError):
            pair.evaluate_complete(text, complete=lambda *_: pytest.fail("no local model allowed"))


def test_coverage_failures_never_fall_back_to_the_original_review(monkeypatch):
    def unavailable(*args):
        raise TimeoutError("offline")

    monkeypatch.setattr(coverage, "direct_speech", unavailable)
    with pytest.raises(TimeoutError):
        review(effects=coverage.POWER)
    frame = Snapshot("private", "obs", time.time(), ((False, 70, 3500),) * 4, "room", True)
    req = rpc.packet(TEXT, frame, "d" * 32) | {"pair_only": True}
    monkeypatch.setattr(pair, "evaluate_complete", unavailable)
    monkeypatch.setattr(pair, "evaluate", lambda *_: pytest.fail("unexpected fallback"))
    sink = io.BytesIO()
    rpc.serve(io.BytesIO(json.dumps(req).encode() + b"\n"), sink)
    assert json.loads(sink.getvalue()) == {"error": "unavailable"}


def test_independent_effects_can_refuse_a_partial_plan_but_cannot_grant_it():
    assert review(effects=coverage.POWER) == review()
    assert review("以打开灯带1、关闭射灯为例", effects=coverage.POWER, speech="示例") == {
        "source": pair.SOURCE,
        "reason": "not_immediate",
    }
    for effect in (coverage.LEVEL, coverage.OTHER):
        result = review("打开灯带1，关闭射灯，光再轻一点", effects=effect)
        assert result == {"source": pair.SOURCE, "reason": "incomplete"}
    for changes in (
        {"purpose": "help"},
        {"order": "明确时序词"},
        {"place": "待核实"},
        {"ops": ("off", "on")},
    ):
        assert "goals" not in review(effects=coverage.POWER, **changes)


def test_exact_brightness_and_its_target_must_match_the_independent_view():
    params = dict(edits={"灯带1": "设亮度"}, ops=("bright", "off"), value=True)
    ask = "灯带1调到35%，射灯关掉"
    assert review(ask, effects=coverage.LEVEL, **params) == review(ask, **params)
    for companion in (coverage.KEEP, "不明"):
        assert "goals" not in review(ask, effects=coverage.LEVEL, companion=companion, **params)
    for effect in (coverage.POWER, coverage.OTHER):
        assert "goals" not in review(ask, effects=effect, **params)
    assert "goals" not in review(ask, effects=coverage.POWER)


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        "null",
        "[]",
        '{"类别":"开关","类别":"其他"}',
        '{"类别":"开关","x":1}',
        '{"类别":1}',
        '{"类别":"未知"}',
    ],
)
def test_invalid_coverage_reply_cannot_masquerade_as_power(bad):
    with pytest.raises(ValueError):
        coverage.classify(TEXT, lambda *_: bad)


@pytest.mark.parametrize(
    "ops",
    [
        (),
        ("off",),
        ("off", "on", "preserve"),
        ("preserve", "preserve"),
        ("bright", "bright"),
        ("read", "off"),
        ("on", "delay_off"),
    ],
)
def test_effect_categories_do_not_cover_incomplete_or_unsupported_pairs(ops):
    assert not any(
        coverage.matches(k, ops) for k in (coverage.POWER, coverage.KEEP, coverage.LEVEL, coverage.OTHER)
    )


def test_preservation_is_not_a_second_write():
    assert coverage.matches(coverage.KEEP, ("preserve", "off"))
    assert not coverage.matches(coverage.POWER, ("preserve", "off"))
    assert not coverage.matches(coverage.KEEP, ("on", "off"))
    assert coverage.matches(coverage.LEVEL, ("bright", "preserve"))
    assert not coverage.matches(coverage.OTHER, ("on", "preserve"))


@pytest.mark.parametrize("label,ok", [(coverage.KEEP, True), (coverage.POWER, False), ("不明", False)])
def test_companion_must_agree_with_explicit_preservation(label, ok):
    def answer(prompt, source, schema, limit):
        assert prompt == coverage.OTHER_LAMP
        assert json.loads(source) == {"原话": "台灯亮度调成40%，壁灯别动"}
        return json.dumps({"类别": label})

    assert coverage.level_companion("台灯亮度调成40%，壁灯别动", ("preserve", "bright"), answer) is ok
    assert not coverage.level_companion(TEXT, ("on", "off"), lambda *_: pytest.fail("not a level request"))
