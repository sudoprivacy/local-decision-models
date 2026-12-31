"""On-demand local rehearsal with independently hosted room and keep-review models.

The private driver supplies two authenticated request/response functions.
Labels never enter the web process or model request. Wrong *simulated*
actions are restored and reported separately from declined or missing ones.
"""

from copy import deepcopy
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from office_power_native import FIELD, _local_service, _read, _runtime, _submit

# Resolve the pinned release first.
from home_base_office_power import PowerCase, baseline  # isort: skip


def web_process():
    return _runtime("office_keep_resident_web.py")


def exercise(
    send,
    lamp_group,
    request,
    tmp_path,
    monkeypatch,
    *,
    text,
    room,
    catalog,
    catalog_pin,
    kit_pin,
    planner,
    reviewer,
    initial=None,
    room_options=False,
    context_devices=(),
    intent_first=False,
):
    from test_absolute_lamp_field import __file__ as fixture_file

    assert __debug__ and FIELD / "tests" / "test_absolute_lamp_field.py" == Path(fixture_file).resolve()
    gateway, nodes, payload, _, legacy, _ = lamp_group
    assert gateway.address[0] == "127.0.0.1" and legacy.config["environment"] == "fixture"
    start_state = baseline() if initial is None else initial
    assert [row[0] for row in start_state] == [row[0] for row in baseline()]
    for node, (name, power, level, color) in zip(nodes, start_state, strict=True):
        node.update(n=name, params=dict(p=power, l=level, ct=color))
    ids = {n["n"]: n["id"] for n in nodes}
    handles = {m["name"]: m["handle"] for m in payload("fixture-map", False)["advice"]["members"]}
    packets = []
    original = gateway.respond

    def capture(query):
        if query["method"] == "gateway_set.prop":
            packets.append(deepcopy(query["nodes"]))
        return original(query)

    monkeypatch.setattr(gateway, "respond", capture)
    before = _read(gateway, ids)
    PowerCase("fixture", before=start_state).check(before, finished=False)
    server, config, mock, _ = request.getfixturevalue("baseline_bridge")
    assert mock is gateway and server.server_address[0] == "127.0.0.1"
    assert server.auth == b"Bearer test-service" and config["environment"] == "office"
    message = uuid4().hex
    assert type(room_options) is bool and (room_options or not context_devices)
    assert type(intent_first) is bool and (room_options or not intent_first)
    assert all(d["product_type"] in (6, 7, 13, 138) for d in context_devices)
    row = dict(
        arm="candidate",
        text=text,
        message=message,
        room=room,
        catalog=str(catalog),
        catalog_pin=catalog_pin,
        kit_pin=kit_pin,
        before=before,
        port=server.server_port,
        handles=handles,
        room_options=room_options,
        context_devices=context_devices,
        intent_first=intent_first,
    )
    events, times, ids_seen = [], [], set()
    start = monotonic_ns()
    response = send(row)
    first = ("planner", "sample") if intent_first else ("sample", "planner")
    for phase in (*first, "reviewer", "sample", "planner"):
        if "calls" in response:
            break
        assert set(response) == {phase}
        data = response[phase]
        events.append(phase)
        t = monotonic_ns()
        if phase == "sample":
            assert data is True
            result = _read(gateway, ids)
            assert result == before
        else:
            assert data["text"] == text
            nonce = data["id" if phase == "planner" else "request_id"]
            assert nonce not in ids_seen
            ids_seen.add(nonce)
            result = (planner if phase == "planner" else reviewer)(data)
        times.append(round((monotonic_ns() - t) / 1e6))
        response = send(result)
    assert set(response) == {"summary", "calls", "receipt"}
    elapsed = round((monotonic_ns() - start) / 1e6)
    after = _read(gateway, ids)
    receipt = response["receipt"]
    actual = None
    if receipt:
        assert response["calls"] == ["sample", "first", "pair", "blind", "sample", "second"]
        assert events == [*first, "reviewer", "sample", "planner"]
        assert receipt["environment"] == config["environment"] and receipt["message"] == message
        assert receipt["executed"] is receipt["gateway_ack"] is True
        name = receipt["lamp_name"]
        goal = receipt["requested_power"]
        assert type(goal) is bool and receipt["power_after"] is goal and before[name][0] is not goal
        assert receipt["status"] == "power_observed" and receipt.get("target_handle") == handles[name]
        actual = (name, goal)
        PowerCase("power_keep", (actual,), start_state).check(after, finished=True)
        assert len(packets) == 1
        with _local_service(gateway, legacy, tmp_path / "restore.json") as restore_port:
            _submit(
                send,
                restore_port,
                handles,
                "恢复模拟房间电源",
                message + "-restore",
                0,
                ((name, before[name][0]),),
                after,
                tally={"verified_replays": 0},
            )
        for packet, target in zip(packets, (goal, before[name][0]), strict=True):
            (node,) = packet
            assert node["nt"] == 2 and node["id"] == ids[name] and set(node["set"]) == {"p"}
            assert node["set"]["p"] is target
    else:
        assert before == after and not packets
    assert gateway.mock_commands_sent == len(packets) == (2 if receipt else 0)
    PowerCase("fixture", before=start_state).check(_read(gateway, ids), finished=False)
    return dict(
        actual=actual,
        events=events,
        times=times,
        elapsed=elapsed,
        packets=len(packets),
        calls=response["calls"],
        summary=response["summary"],
    )
