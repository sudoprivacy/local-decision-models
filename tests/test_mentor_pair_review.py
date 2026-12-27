"""Exercise scope disagreement, wire separation and parameter binding without weights."""

import io
import json
import time

import pytest

from ldm.mentor import native_power as rpc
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
):
    def complete(prompt, source, schema, limit):
        assert json.loads(source)["原话"] == text
        if prompt == SCOPE_REVIEW:
            return json.dumps({"地点": place})
        if prompt == pair.ORDER_PROMPT:
            assert set(json.loads(source)) == {"原话"}
            return json.dumps({"时序判断": order})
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

    return pair.evaluate(text, score=score, roles=roles, complete=complete)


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


def test_pair_envelope_not_interchangeable_with_blind_vote_or_single_lamp_proposal(monkeypatch):
    frame = Snapshot("private", "obs", time.time(), ((False, 70, 3500),) * 4, "room", True)
    req = rpc.packet(TEXT, frame, "b" * 32) | {"pair_only": True}
    seen = []
    expected = review()

    def evaluate(text):
        seen.append(text)
        return expected

    monkeypatch.setattr(pair, "evaluate", evaluate)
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
