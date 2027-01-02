"""Opt-in Windows rehearsal with frozen, independently captured model answers.

The operator and the LAN are simulated. The plugin, its approval ledger,
the local HTTP bridge and the signed field process are the pinned releases.
Replay never sends a stored correlation envelope as current evidence.
"""

from copy import deepcopy
from functools import partial
from time import sleep
from uuid import uuid4

from office_power_native import _local_service, _read, _runtime, _submit

# Resolve the field release first, then add decision modules.
import home_base_room_service as svc  # isort: skip
from home_base_office_power import frame  # isort: skip
from ldm.mentor import keep_review, native_power  # isort: skip


def web_process(*, hold_note=False):
    return _runtime("office_pair_note_web.py" if hold_note else "office_pair_resident_web.py")


def _review(packet, frozen):
    original, answer = frozen
    assert dict(packet, request_id=original["request_id"], observed_at=original["observed_at"]) == original
    assert native_power._binding(original) == answer["binding"]
    pair = dict(original, schema=native_power.SCHEMA, pair_only=True)
    stored = answer["pair"]
    assert all(stored[k] == pair[k] for k in ("schema", "request_id", "observed_at"))
    assert native_power._binding(pair) == stored["binding"]
    request = keep_review._request(packet)
    inner = dict(
        stored,
        request_id=request["request_id"],
        observed_at=request["observed_at"],
        binding=native_power._binding(request),
    )
    result = dict(answer, binding=native_power._binding(packet), pair=inner)
    keep_review.checked(packet, result)
    return result


def _planner(packet, frozen):
    req, answer = frozen
    assert dict(packet, id=req["id"]) == req and packet["id"] != req["id"]
    svc.unpack(req, answer)
    bound = svc.wire.digest(
        [packet, answer["plan"], answer["planner_ms"], answer["batches"], answer["scope_batches"]]
    )
    return dict(answer, binding=bound)


def _operator(card, before, targets, power, cancel):
    (action,) = card["action_requests"]
    assert action["name"] == "ask_user_question"
    (question,) = action["args"]["questions"]
    assert {n for n in before if n in question["question"]} == set(targets)
    label = question["options"][0]["label"]
    assert label == ("确认开灯" if power else "确认关灯") + " · 2 项"
    if cancel:
        return dict(decisions=[dict(type="reject")])
    return dict(decisions=[dict(type="respond", message=question["header"] + ": " + label)])


def fixture_site(lamp_group, request, monkeypatch, observed, *, fault=None):
    """Start the pinned process against this test's four loopback lamps."""
    from site_lamp_status import named_lamps
    from site_lamp_turn import device

    assert __debug__
    gateway, nodes, payload, _, legacy, _ = lamp_group
    assert legacy.config["environment"] == "fixture" and gateway.address[0] == "127.0.0.1"
    for node, (name, power_before, level, kelvin) in zip(nodes, frame(observed), strict=True):
        node.update(n=name, params=dict(p=power_before, l=level, ct=kelvin))
    ids = {n["n"]: n["id"] for n in nodes}
    handles = {m["name"]: m["handle"] for m in payload("fixture-map", False)["advice"]["members"]}
    packets = []
    real = gateway.respond

    def capture(query):
        if query["method"] == "gateway_set.prop":
            packets.append(deepcopy(query["nodes"]))
            if len(packets) == 1 and fault == "partial":
                # Acknowledge the packet after applying just its first member.
                return real(dict(query, nodes=query["nodes"][:1]))
        return real(query)

    monkeypatch.setattr(gateway, "respond", capture)
    before = _read(gateway, ids)
    assert before == observed
    server, cfg, gw, _ = request.getfixturevalue("baseline_bridge")
    assert gateway is gw and server.server_address[0] == "127.0.0.1" and server.auth == b"Bearer test-service"
    assert cfg["environment"] == "office" and server.field_worker is not None
    server.call_device = partial(device, run_command=server.field_worker.run_command)
    server.read_named_lamps = lambda c: named_lamps(c, reader=gateway.reader())
    return gateway, legacy, ids, handles, packets, before, server


def employee_message(text, before, handles, server, context):
    message = uuid4().hex
    assert set(context) == {"room", "catalog", "catalog_pin", "kit_pin", "context_devices"}
    return dict(
        arm="candidate",
        text=text,
        message=message,
        before=before,
        port=server.server_port,
        handles=handles,
        room_options=True,
        intent_first=True,
        **context,
    )


def exercise(
    send, lamp_group, request, monkeypatch, tmp_path, *, planners, review, targets, power, context, fault=None
):
    """Exercise two real changes and a separate fixture restoration, or an explicit fault."""
    assert __debug__ and fault in (None, "cancel", "partial", "disagree")
    assert type(power) is bool and len(set(targets)) == len(targets) == 2
    assert len(planners) == 2 and planners[0][0]["id"] != planners[1][0]["id"]
    text, observed = review[0]["text"], review[0]["lamps"]
    assert all(n in text and observed[n][0] is not power for n in targets)
    gateway, legacy, ids, handles, packets, before, server = fixture_site(
        lamp_group, request, monkeypatch, observed, fault=fault
    )
    row = employee_message(text, before, handles, server, context)
    message = row["message"]
    output = send(row)
    events = []
    nonces = set()
    for _ in range(8):
        if "calls" in output:
            break
        (phase,) = output
        data = output[phase]
        events.append(phase)
        if phase in ("planner", "reviewer"):
            nonce = data.get("request_id", data.get("id"))
            assert nonce and nonce not in nonces
            nonces.add(nonce)
        if phase == "planner":
            result = _planner(data, planners[events.count(phase) - 1])
        elif phase == "reviewer":
            result = _review(data, review)
        elif phase == "sample":
            sleep(0.025)
            result = _read(gateway, ids)
        elif phase == "card":
            assert not packets
            result = _operator(data, before, targets, power, fault == "cancel")
        else:
            raise AssertionError("unexpected_phase")
        output = send(result)
    after = _read(gateway, ids)
    assert gateway.mock_commands_sent == len(packets)
    expected = ["planner", "sample", "reviewer"]
    if fault in ("cancel", "disagree"):
        assert events == expected + (["card"] if fault == "cancel" else [])
        assert "office_batch_readback" not in output["metadata"]
        assert not packets and before == after
        return output
    assert events == expected + ["card", "sample", "planner", "sample"]
    report = output["metadata"]["office_batch_readback"]
    assert report["targets"] == report["retained_lamps"] == 2 and report["retained_lamps_changed"] == 0
    assert output["metadata"]["office_batch_score"]["selected_members"] == 2
    (packet,) = packets
    assert len(packet) == 2 and {x["id"] for x in packet} == {ids[n] for n in targets}
    assert all(x["nt"] == 2 and x["set"] == dict(p=power) for x in packet)
    partial_effect = fault == "partial"
    changed = {x["id"] for x in (packet[:1] if partial_effect else packet)}
    assert report["verified_writes"] == report["at_goal"] == len(changed)
    assert report["status"] == ("mismatch" if partial_effect else "verified")
    if partial_effect:
        assert report["write_receipts_complete"] is False and "待核对" in output["summary"]
    expected = deepcopy(before)
    restore = []
    for name in before:
        if ids[name] in changed:
            expected[name][0] = power
            restore.append((name, before[name][0]))
    assert after == expected
    with _local_service(gateway, legacy, tmp_path / "recovery.json") as port:
        _submit(
            send,
            port,
            handles,
            "恢复模拟房间电源",
            message + "-restore",
            0,
            restore,
            after,
            tally={"verified_replays": 0},
        )
    assert _read(gateway, ids) == before and len(packets) == gateway.mock_commands_sent == 2
    assert {x["id"] for x in packets[1]} == changed and len(packets[1]) == len(changed)
    return output
