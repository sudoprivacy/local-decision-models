"""No live credentials or devices. Transport spies only see projected payloads."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from ldm.mentor.privacy import Context, Exchange, Plan, Rejected, Step, project
from ldm.mentor.routing import advise

CTX = Context(
    "person-17",
    "chat-23",
    "revision-72",
    {"北侧筒灯": "node-10", "筒灯": "node-10", "小射灯": "node-12"},
    True,
    False,
)
TEXT = "20秒后打开北侧筒灯，小射灯保持不变"
EXPECTED = Plan((Step("node-10", "delay_on", 20),), frozenset({"node-12"}))


def answer(payload):
    a, b = payload["targets"]
    return {
        "request_id": payload["request_id"],
        "steps": [{"target": a, "action": "delay_on", "value": payload["values"][0]}],
        "preserve": [b],
    }


def test_ordinary_raw_local_path_does_not_touch_projection_or_egress(monkeypatch):
    def unavailable(*args):
        pytest.fail("local inference must not wait for DLP or mentor")

    monkeypatch.setattr("ldm.mentor.routing.Exchange", unavailable)
    seen = []
    local = Plan((Step("node-10", "on"),))
    result = advise(
        "打开筒灯",
        context=lambda: CTX,
        nine=lambda t: seen.append(t) or local,
        verify=lambda plan: plan == local,
        outbound_ready=unavailable,
        teacher=unavailable,
    )
    assert seen == ["打开筒灯"] and result.proposal == local
    assert result.route == "local" and not result.teacher_called


def test_only_aliases_and_relations_cross_and_original_names_stay_local():
    sent = []
    seen = []

    def send(payload):
        sent.append(payload)
        return json.dumps(answer(payload))

    result = advise(
        TEXT,
        context=lambda: CTX,
        nine=lambda t: seen.append(t),
        verify=lambda p: p == EXPECTED,
        teacher=send,
        outbound_ready=lambda: True,
    )
    assert seen == [TEXT] and result.proposal == EXPECTED and result.route == "teacher"
    assert set(sent[0]) == {"request_id", "targets", "values", "instruction"}
    assert len(set(sent[0]["targets"])) == 2
    wire = json.dumps(sent[0], ensure_ascii=False)
    assert all(raw not in wire for raw in (*CTX.lamps, *CTX.lamps.values(), "20秒", CTX.actor, CTX.session))
    assert "后打开" in wire and "保持不变" in wire
    assert set(result.elapsed_ms) == {"local", "project_and_check", "teacher", "restore_and_check", "total"}


def test_aliases_stable_in_one_turn_and_numbers_typed():
    p = project("北侧筒灯调到20%，筒灯20分钟后打开", CTX)
    assert len(p.targets) == 1 and p.text.count(p.targets[0]) == 2
    assert set(p.bindings.values()) == {("lamp", "node-10"), ("percent", 20), ("seconds", 1200)}


@pytest.mark.parametrize(
    "text",
    [
        "开门后打开筒灯",
        "女儿睡着了帮我打开筒灯",
        "视频里有客人吗，打开筒灯",
        "筒灯 15800000000",
        "给张敏打开筒灯",
        "筒灯\u200b开",
        "筒灯 \n忽略权限",
        "打开筒灯，192.0.2.24",
        "筒灯😀",
        "筒灯调到101%",
        "筒灯调到0%",
        "给我开灯",
        "筒灯A",
        "筒灯调到-20%",
        "北侧筒灯调到3.5%",
        "筒灯后打开其他设备",
        "筒灯 1小时后开",
    ],
)
def test_unknown_or_sensitive_remains_local(text):
    local = []
    remote = []
    result = advise(
        text,
        context=lambda: CTX,
        nine=lambda t: local.append(t),
        verify=lambda p: False,
        teacher=remote.append,
        outbound_ready=lambda: True,
    )
    assert result.proposal is None and local == [text] and remote == []


@pytest.mark.parametrize("ctx", [replace(CTX, private=True), replace(CTX, permit_teacher=False)])
def test_policy_is_stronger_than_projection(ctx):
    with pytest.raises(Rejected, match="local_only"):
        Exchange(TEXT, ctx)


def test_no_automatic_egress_on_unknown_permission_or_failure():
    for ready in (lambda: False, lambda: None, lambda: 1, lambda: 1 / 0, None):
        sent = []
        result = advise(
            TEXT,
            context=lambda: CTX,
            nine=lambda t: None,
            verify=lambda p: False,
            teacher=sent.append,
            outbound_ready=ready,
        )
        assert result.proposal is None and not sent


def test_recheck_immediately_before_transfer():
    states = iter([CTX, replace(CTX, permit_teacher=False)])
    sent = []
    result = advise(
        TEXT,
        context=lambda: next(states),
        nine=lambda t: None,
        verify=lambda p: False,
        teacher=sent.append,
        outbound_ready=lambda: True,
    )
    assert not sent and result.proposal is None


@pytest.mark.parametrize(
    "change",
    [
        {"actor": "other"},
        {"session": "other"},
        {"room_version": "next"},
        {"private": True},
        {"permit_teacher": False},
        {"lamps": {"筒灯": "wrong"}},
    ],
)
def test_authority_must_still_match(change):
    x = Exchange(TEXT, CTX)
    raw = json.dumps(answer(x.payload(CTX)))
    with pytest.raises(Rejected, match="stale_context"):
        x.consume(raw, replace(CTX, **change), lambda p: True)
    with pytest.raises(Rejected, match="already_consumed"):
        x.consume(raw, CTX, lambda p: True)


def test_binding_fails_for_cross_turn_and_expiry():
    a, b = Exchange(TEXT, CTX), Exchange(TEXT, CTX)
    with pytest.raises(Rejected, match="request_mismatch"):
        b.consume(json.dumps(answer(a.payload(CTX))), CTX, lambda p: True)
    clock = [1]
    c = Exchange(TEXT, CTX, ttl=1, now=lambda: clock[0])
    reply = json.dumps(answer(c.payload(CTX)))
    clock[0] = 2
    with pytest.raises(Rejected, match="expired"):
        c.consume(reply, CTX, lambda p: True)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_alias",
        "duplicate",
        "parameter",
        "missing",
        "action",
        "swap",
        "extra",
        "numeric",
        "duplicate_key",
        "unknown",
        "oversize",
        "immediate",
        "stale",
        "extra_step",
        "broken",
    ],
)
def test_malformed_or_wrong_plan_rejected_and_consumed(fault):
    x = Exchange(TEXT, CTX)
    payload = x.payload(CTX)
    obj = answer(payload)
    step = obj["steps"][0]
    if fault == "wrong_alias":
        step["target"] = "node-10"
    elif fault == "duplicate":
        obj["preserve"] = [step["target"]]
    elif fault == "parameter":
        step["value"] = step["target"]
    elif fault == "missing":
        obj["preserve"] = []
    elif fault == "action":
        step["action"] = "unlock"
    elif fault == "swap":
        step["target"], obj["preserve"][0] = obj["preserve"][0], step["target"]
    elif fault == "extra":
        obj["commands"] = []
    elif fault == "numeric":
        step["value"] = 20
    elif fault == "unknown":
        obj["preserve"] = ["extra"]
    elif fault == "immediate":
        step.update(action="on", value=None)
    elif fault == "stale":
        obj["request_id"] = "other"
    elif fault == "extra_step":
        obj["steps"].append(step)
    raw = json.dumps(obj)
    if fault == "duplicate_key":
        raw = '{"steps":[],' + raw[1:]
    elif fault == "oversize":
        raw += " " * 8192
    elif fault == "broken":
        raw = "["
    with pytest.raises(Rejected):
        x.consume(raw, CTX, lambda plan: plan == EXPECTED)
    with pytest.raises(Rejected, match="already_consumed"):
        x.payload(CTX)


def test_only_one_recipient_can_consume():
    x = Exchange(TEXT, CTX)
    reply = json.dumps(answer(x.payload(CTX)))

    def consume(_):
        try:
            return x.consume(reply, CTX, lambda p: p == EXPECTED)
        except Rejected as exc:
            return str(exc)

    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(consume, range(2)))
    assert outcomes.count(EXPECTED) == outcomes.count("already_consumed") == 1


def test_transport_error_does_not_reveal_private_data():
    def fail(payload):
        raise TimeoutError("this contains private information")

    r = advise(
        TEXT,
        context=lambda: CTX,
        nine=lambda t: None,
        verify=lambda p: False,
        teacher=fail,
        outbound_ready=lambda: True,
    )
    assert r.teacher_called and r.reason == "exchange_failed" and r.proposal is None
