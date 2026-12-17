"""Native employee middleware and signed field HTTP with an isolated, stateful room."""

import importlib.util
import json
import os
import sys
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_office_scene_ingress import paired_scene_service as paired_scene_service
from test_office_scene_plan import site


@pytest.fixture
def employee_room(site, tmp_path, monkeypatch, request):
    pytest.importorskip("moss_harness")
    from langchain_core.messages import AIMessage, HumanMessage

    source = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
    spec = importlib.util.spec_from_file_location("employee_scene_plugin", source,
                                                  submodule_search_locations=[str(source.parent)])
    app = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, app)
    spec.loader.exec_module(app)
    from employee_scene_plugin import lamp_review, lamp_score_receipt as sig, office_scene_plan as planner

    recipe, status, policy, snapshot = site
    if getattr(request, "param", None) == "mixed_lamps":
        recipe["steps"] = [{"targets": "named_lamps",
                            "goals": {"device-1": True, "device-2": True, "device-3": False, "device-4": False}}]
    independent_contacts = getattr(request, "param", None) == "independent_contacts"
    if independent_contacts:
        recipe["steps"][-1]["execution"] = "independent_nodes"
    key = tmp_path / "fixture.key"
    key.write_bytes(b"scene fixture key material for an isolated local test")
    token = key.read_text()
    digest = "e" * 64
    policy.update(actor="test-user", thread="test-thread", room_advice=True, host="127.0.0.1",
                  service_key=token, web_score_key_file=str(key), curtain_web_score_key_file=str(key),
                  channel_web_score_key_file=str(key), curtain_policy_sha256=digest, channel_policy_sha256=digest)
    counts = {}
    for row, enrollment in zip(snapshot["devices"], status["read_nodes"], strict=True):
        kind = row["product_type"]
        counts[kind] = counts.get(kind, 0) + 1
        if kind in (7, 13):
            label = {7: "双路继电器", 13: "开关面板"}[kind] + str(counts[kind])
            for address in policy["room_batch_contacts"]:
                if address[0] == row["label"]:
                    address[0] = label
            row["label"] = enrollment["label"] = label
            row["state"]["backlight_on"] = False
        if kind == 129:
            row["product_type"] = enrollment["product_type"] = 138
        if kind == 3:
            if not row["demo_lamp"]:
                del row["demo_lamp"]
            row["state"]["brightness_percent"] = 80
    rows = {row["label"]: row for row in snapshot["devices"]}
    control = SimpleNamespace(bad_vote=False, no_ack=False, drift=False, writes=[], frames=[], questions=[])
    raw = "  按之前存的收工场景办吧  "
    if getattr(request, "param", None) == "catalog_name":
        raw = recipe["name"]
    if getattr(request, "param", None) == "scene_request":
        raw = f"  咱们{recipe['name']}吧  "
    user = HumanMessage(content=raw, id="fixture-turn")
    model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
    control.model = model
    control.snapshot = snapshot
    control.group_fault = None
    control.group_sizes = []
    control.read_count = 0
    control.timing_header = lambda _: None
    control.sample_time = lambda: datetime.now(UTC).isoformat()
    control.on_write = None
    control.on_contact = None

    def invoke(messages, **kwargs):
        system, original = messages
        assert original.content == raw
        protocol, data = system.content.split("\n", 1)
        frame = json.loads(data)
        control.frames.append((protocol, frame))
        answer = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=8)
        if protocol == "residential.room.with_scenes.v1":
            answer.update(target="scene", action="run_scene", scene_id=recipe["id"],
                          revision=frame["catalog"]["revision"], observed_at=frame["room"]["observed_at"])
        else:
            assert protocol == "residential.scene.steps.v1"
            actions = {"power": "turn_off", "position_percent": "position", "channel_power": "open_contact"}
            votes = [dict(s, action="turn_on" if s["property"] == "power" and s["goal"] else actions[s["property"]])
                     for s in frame["steps"]]
            if control.bad_vote:
                votes[-1]["action"] = "keep"
            answer.update(scene_id=recipe["id"], revision=frame["revision"], observed_at=frame["observed_at"],
                          steps=votes)
        return AIMessage(content=json.dumps(answer))

    def decide(envelope):
        question, = envelope["action_requests"][0]["args"]["questions"]
        control.questions.append(question)
        return {"decisions": [{"type": "respond", "message": question["header"] + ": " + question["options"][0]["label"]}]}

    model.invoke.side_effect = invoke
    monkeypatch.setattr(lamp_review, "interactive", lambda: True)
    monkeypatch.setattr(lamp_review, "interrupt", decide)
    monkeypatch.setattr(app, "runtime_config", lambda _: {"configurable": {"thread_id": "test-thread", "user": "test-user"}})

    def field(path, body):
        assert body["actor"] == policy["actor"] and body["thread"] == policy["thread"]
        if path == "/room-property-observation":
            control.read_count += 1
            if control.drift and control.writes:
                snapshot["devices"][0]["state"]["brightness_percent"] = 55
            return dict(snapshot, observed_at=control.sample_time(), request_id=body["request_id"])
        assert body["text"] == raw
        if control.on_write:
            control.on_write()
        control.writes.append(path)
        if path == "/scene-curtain-request":
            return control.field_curtain(body)
        args = [body[k] for k in ("actor", "thread", "message", "text")]
        advice = body["advice"]
        receipt = dict(message=body["message"], environment="fixture", executed=True, gateway_ack=True,
                       model_action=advice["model_action"])
        if path == "/absolute-lamp-group":
            sig.verify_lamp_group(key, advice, sig.request_digest(*args))
            items = []
            control.group_sizes.append(len(advice["members"]))
            if control.group_fault in ("prior", "prior_foreign", "prior_wrong_member", "prior_ambiguous"):
                blocked = advice["members"][-1]["message"]
                return dict(message="foreign" if control.group_fault == "prior_foreign" else body["message"],
                            status="previous_power_unresolved",
                            blocked_member="foreign" if control.group_fault == "prior_wrong_member" else blocked,
                            executed=None if control.group_fault == "prior_ambiguous" else False)
            if control.group_fault in ("field_pending", "foreign_pending", "missing_executed"):
                reply = dict(message=body["message"], status="pending_reconciliation", executed=None)
                if control.group_fault == "foreign_pending":
                    reply["message"] = "another-request"
                if control.group_fault == "missing_executed":
                    del reply["executed"]
                return reply
            for index, member in enumerate(advice["members"]):
                goal = member.get("goal", advice["model_action"] == "turn_on")
                label = member["name"]
                assert member["handle"] == snapshot["lamp_bindings"][label].get("target_handle")
                assert rows[label]["state"]["power"] is member["before"] is not goal
                moved = not (control.group_fault == "partial" and index == 1)
                if moved:
                    rows[label]["state"]["power"] = goal
                matched = moved and control.group_fault != "ack_lost"
                items.append(dict(receipt, message=member["message"], lamp_name=label, target_handle=member["handle"],
                                  model_action="turn_on" if goal else "turn_off",
                                  requested_power=goal, power_after=rows[label]["state"]["power"],
                                  gateway_ack=True if matched else None, executed=True if matched else None,
                                  status="power_observed" if matched else "pending_reconciliation"))
            result = dict(message=body["message"], packet_acknowledged=control.group_fault != "ack_lost",
                          status="requires_review" if control.group_fault else "verified", members=items)
            if control.group_fault == "mismatched":
                result["members"].reverse()
            if control.group_fault == "wrong_direction":
                result["members"][-1]["model_action"] = "turn_on" if not goal else "turn_off"
            return result
        if path == "/absolute-lamp-turn":
            label = advice["lamp_name"]
            sig.verify_named(key, advice, sig.lamp_context(*args, body.get("target_handle")), label)
            rows[label]["state"]["power"] = False
            receipt.update(status="power_observed", requested_power=False, power_after=False,
                           lamp_name=label, target_handle=body.get("target_handle"))
        elif path == "/room-curtain-turn":
            sig.verify_room_curtain(key, advice, sig.curtain_context(*args, digest), "device-5")
            rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
            receipt.update(status="position_observed", requested_position=50, position_after=50, target_after=50,
                           position_before=advice["position_before"])
        else:
            assert path == "/channel-turn"
            sig.verify_channel(key, advice, sig.policy_context(*args, digest))
            kind = {"panel_channel": "开关面板", "relay_channel": "双路继电器"}[advice["device_kind"]]
            label, channel = kind + str(advice["device_index"]), advice["channel"]
            lost_ack = control.on_contact(label, channel) if control.on_contact else False
            rows[label]["state"]["channel_power"][str(channel)] = False
            receipt.update(status="contact_observed", label=label, channel=channel, requested_closed=False,
                           contact_before=True, contact_after=False, other_contacts_unchanged=True)
            if lost_ack:
                receipt.update(gateway_ack=None, executed=None)
        if control.no_ack:
            receipt.update(gateway_ack=None, executed=None)
        return receipt

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer " + token
            reply = field(self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            encoded = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            if self.path == "/room-property-observation":
                header = control.timing_header(control.read_count)
                if header is not None:
                    self.send_header("Server-Timing", header)
            self.end_headers()
            self.wfile.write(encoded)

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    binding = tmp_path / "binding.json"
    monkeypatch.setenv("MOSSWORK_LAMP_BINDING", str(binding))
    server_class = ThreadingHTTPServer if independent_contacts else HTTPServer
    with server_class(("127.0.0.1", 0), Handler) as server:
        port = server.server_port
        policy.update(port=port, status=dict(host="127.0.0.1", port=port, service_key=token))
        status.update(port=port, actor=policy["actor"], thread=policy["thread"], product_type=3, status_key_file=str(key))
        directory = tmp_path / "LocalDecisionModels" / "OfficeGateway"
        directory.mkdir(parents=True)
        (directory / "status.json").write_text(json.dumps(status))
        revision = planner.prepare(recipe, status, policy, snapshot)["revision"]
        policy["registered_scenes"] = [dict(recipe, description="Synthetic shift change", revision=revision)]
        binding.write_text(json.dumps(policy))

        def use_field_curtain(origin):
            from hashlib import sha256
            root = source.parents[2]
            for path in (root / "scripts", root / "src", source.parent):
                monkeypatch.syspath_prepend(str(path))
            import site_curtain_turn
            import site_scene_curtain
            from site_lamp_turn import model_decision

            monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
            expires = time.time() + 300
            cfg = dict(actor=policy["actor"], thread=policy["thread"], environment="fixture", expires_at=expires,
                       model_origin=origin, ledger=str(tmp_path / "field.sqlite"))
            grant = dict(actor=cfg["actor"], thread=cfg["thread"], product_type=6, property="tp", positions=[50],
                         room_id=2, node_id=5, gateway_identity="fixture", physical_target_confirmed=True,
                         manual_control="wall", expires_at=expires)
            for name in ("web_key", "owner_token", "model_key"):
                path = tmp_path / name
                path.write_bytes(b"test" if name == "model_key" else name.encode() * 16)
                cfg[name + "_file"] = str(path)
                grant[name + "_sha256"] = sha256(path.read_bytes()).hexdigest()
            doc = tmp_path / "LocalDecisionModels/curtain/policy.private.json"
            doc.parent.mkdir()
            doc.write_bytes(json.dumps(grant).encode())
            policy["curtain_policy_sha256"] = cfg["curtain_policy_sha256"] = sha256(doc.read_bytes()).hexdigest()
            del policy["curtain_web_score_key_file"]
            binding.write_text(json.dumps(policy))
            entry = policy["registered_scenes"][0]
            record = site_scene_curtain.registration(binding, cfg, status, entry)
            site_scene_curtain.registration_path(cfg, entry["id"], revision).write_text(json.dumps(record))
            state = rows["device-5"]["state"]

            def query(method, node):
                assert method == "gateway_get.node" and node == 5
                return [{"id": 5, "nt": 2, "pt": 6, "o": True,
                         "params": {"cp": state["position_percent"], "tp": state["target_position_percent"], "rs": 1}}]

            def change(host, port, command, timeout):
                assert command["method"] == "gateway_set.prop" and command["nodes"] == [{"id": 5, "nt": 2, "set": {"tp": 50}}]
                state.update(position_percent=50, target_position_percent=50)
                return {"result": "ok"}

            monkeypatch.setattr(site_curtain_turn, "exchange", change)
            reader = SimpleNamespace(host="127.0.0.1", port=port, timeout=2, query=query)
            control.field_curtain = lambda body: site_scene_curtain.run(cfg, body, lambda: True, model_decision,
                                                                        connect=lambda _: reader)

        control.use_field_curtain = use_field_curtain
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        try:
            control.submit = lambda: app.route(SimpleNamespace(model=model, state={"messages": [user]})).result[0]
            control.binding = binding
            control.rows = rows
            yield control
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.parametrize("case,expected,verified,complete", [
    ("all_families", 12, 12, True), ("only_motor", 1, 1, True), ("all_satisfied", 0, 0, True),
    ("bad_last_vote", 0, 0, False), ("missing_ack", 1, 0, False), ("motor_ack_lost", 1, 0, False),
    ("unrelated_drift", 12, 12, False),
])
def test_native_employee_scene_and_same_message_replay(employee_room, case, expected, verified, complete):
    room = employee_room
    if case in ("only_motor", "motor_ack_lost", "all_satisfied"):
        for row in room.rows.values():
            state = row["state"]
            if "power" in state:
                state["power"] = False
            if "channel_power" in state:
                state["channel_power"] = dict.fromkeys(state["channel_power"], False)
        if case == "all_satisfied":
            room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.bad_vote = case == "bad_last_vote"
    if case == "all_families":
        room.timing_header = lambda n: f"probe;dur=5.00, discovery;dur=7.00, resolve;dur=12.01, observe;dur={n}.25"
    elif case == "all_satisfied":
        room.timing_header = lambda _: "probe;dur=not-a-number"
    room.no_ack = case in ("missing_ack", "motor_ack_lost")
    room.drift = case == "unrelated_drift"
    first = room.submit()
    report = first.response_metadata["office_scene"]
    assert report["complete"] is complete and report["verified_writes"] == verified
    assert report["targets"] == 15 and len(room.writes) == expected
    if complete:
        assert report["at_goal"] == 15 and report["other_properties_unchanged"]
    assert ("本次未发送设备指令" in first.content) == (case == "all_satisfied")
    assert ("写入回执不完整" in first.content) == (case == "motor_ack_lost")
    assert ("场景目标之外" in first.content) == (case == "unrelated_drift")
    assert ("已完成" in first.content) == (complete and verified > 0)
    if case == "all_satisfied":
        assert "执行前就已到位" in first.content and "15/15" in first.content
    if case == "motor_ack_lost":
        assert "15/15" in first.content and "请勿重复执行" in first.content
    if case == "unrelated_drift":
        assert report["at_goal"] == 15 and not report["other_properties_unchanged"]
    if case in ("only_motor", "motor_ack_lost"):
        assert room.writes == ["/room-curtain-turn"]
    if room.no_ack:
        assert report["status"] == "requires_review" and report["at_goal"] == (15 if case == "motor_ack_lost" else 4)
    assert [p for p, _ in room.frames] == ["residential.room.with_scenes.v1"] + (
        [] if case == "all_satisfied" else ["residential.scene.steps.v1"])
    timing = report["timings_ms"]
    assert timing["to_final_result"] >= timing["initial_room_read"] >= 0
    assert ("member_scoring" in timing) == (case != "all_satisfied")
    assert ("to_first_field_call" in timing) == bool(expected)
    assert ("to_first_verified_receipt" in timing) == bool(verified)
    if verified:
        assert timing["to_first_field_call"] <= timing["to_first_verified_receipt"] <= timing["to_final_result"]
    if complete:
        assert timing["final_room_read"] >= 0
    reads = report["room_reads"]
    assert reads[0]["phase"] == "initial_room_read"
    if case == "all_families":
        assert first.response_metadata["office_room_timing"]["room_read_server_ms"]["observe"] == 1.25
        assert len(reads) == room.read_count - 1
        assert [r["phase"] for r in reads] == ["initial_room_read", *(["between_writes_room_reads"] * (len(reads) - 2)), "final_room_read"]
        for n, reading in enumerate(reads, 2):
            assert reading["server_ms"] == {"probe": 5.0, "discovery": 7.0, "resolve": 12.01, "observe": n + 0.25}
            assert reading["elapsed_ms"] >= 0
        assert all("server_ms" not in json.dumps(frame) for _, frame in room.frames)
    else:
        assert all("server_ms" not in r for r in reads)
    assert len(room.questions) == 1
    assert room.submit().response_metadata["office_scene"] == report
    assert len(room.writes) == expected and len(room.questions) == 1


def test_scene_packet_boundaries_respect_order_and_the_field_limit(employee_room):
    from employee_scene_plugin.room_scene import execution_units
    goals = [("power", False)] * 14 + [("position_percent", 50)] + [("power", True)] * 2
    goals.extend([("power", False)] * 2)
    plan = {"members": [{"property": prop, "goal": goal} for prop, goal in goals],
            "observations": [True] * 14 + [0, False, False, True, False]}
    assert list(execution_units(plan, True)) == [list(range(13)), [13], [14], [15, 16], [17]]
    assert list(execution_units(plan, False)) == [[i] for i in range(18)]


@pytest.mark.parametrize("employee_room", ["mixed_lamps"], indirect=True)
@pytest.mark.parametrize("supported,fault,packets,verified", [
    (False, None, [2, 2], 4), (True, None, [4], 4), (True, "wrong_direction", [4], 0),
    (True, "partial", [4], 3), (True, "ack_lost", [4], 0),
])
def test_registered_mixed_lamp_scene(employee_room, supported, fault, packets, verified):
    room = employee_room
    room.snapshot.update(group_lamp_power=True, group_lamp_member_goals=supported)
    room.group_fault = fault
    for i in range(1, 5):
        room.rows[f"device-{i}"]["state"]["power"] = i > 2
    reply = room.submit()
    report = reply.response_metadata["office_scene"]
    assert report["complete"] is (fault is None)
    assert report["verified_writes"] == verified
    assert room.group_sizes == packets
    assert room.submit().response_metadata["office_scene"] == report
    assert room.writes == ["/absolute-lamp-group"] * len(packets)
    if fault is None:
        assert [room.rows[f"device-{i}"]["state"]["power"] for i in range(1, 5)] == [True, True, False, False]
        assert report["at_goal"] == 4 and report["other_properties_unchanged"]


def test_contact_waves_separate_siblings_and_stop_at_other_device_types(employee_room):
    from employee_scene_plugin.room_scene import execution_units
    def contact(node):
        return dict(property="channel_power", goal=False, room_id=1, node_id=node)
    members = [contact(node) for node in (1, 2, 2, 3, 4, 5)]
    members += [dict(property="position_percent", goal=50), contact(6)]
    plan = dict(members=members, observations=[True] * 6 + [0, True], independent_contacts=True)
    assert list(execution_units(plan, False)) == [[0, 1], [2, 3, 4], [5], [6], [7]]
    plan["independent_contacts"] = False
    assert list(execution_units(plan, False)) == [[i] for i in range(8)]


@pytest.mark.parametrize("employee_room", ["independent_contacts"], indirect=True)
@pytest.mark.parametrize("lost_ack", [False, True])
def test_scene_overlaps_distinct_nodes_and_reconciles_each_receipt(employee_room, lost_ack):
    from employee_scene_plugin import room_batch
    room = employee_room
    labels = sorted(row["label"] for row in room.rows.values() if "channel_power" in row["state"])[:4]
    for row in room.rows.values():
        state = row["state"]
        if "power" in state:
            state["power"] = False
        if "position_percent" in state:
            state.update(position_percent=50, target_position_percent=50)
        if "channel_power" in state:
            state["channel_power"] = {k: row["label"] in labels and k == "1" for k in state["channel_power"]}
    arrived = []
    waiting = Barrier(3, timeout=5)

    def field_reply(label, channel):
        assert channel == 1
        arrived.append(label)
        if label in labels[:3]:
            waiting.wait()
        return lost_ack and label == labels[1]

    room.on_contact = field_reply
    report = room.submit().response_metadata["office_scene"]
    expected = labels[:3] if lost_ack else labels
    assert sorted(arrived) == expected
    assert report["complete"] is (not lost_ack)
    assert report["verified_writes"] == (2 if lost_ack else 4)
    assert report["at_goal"] == (14 if lost_ack else 15)
    assert report["other_properties_unchanged"]
    with closing(room_batch.database()) as db:
        statuses = [json.loads(r[0])["status"] for r in db.execute("SELECT data FROM batch_items")]
    assert statuses.count("contact_observed") == report["verified_writes"]
    assert statuses.count("unverified") == int(lost_ack)
    assert room.submit().response_metadata["office_scene"] == report
    assert sorted(arrived) == expected


@pytest.mark.parametrize("fault,verified,missing", [(None, 15, 0), ("partial", 3, 1),
                                                   ("ack_lost", 0, 4), ("mismatched", 0, 4)])
def test_scene_lamps_share_a_packet_and_never_resend(employee_room, fault, verified, missing):
    room = employee_room
    room.snapshot["group_lamp_power"] = True
    room.group_fault = fault
    for row in room.rows.values():
        if row["product_type"] == 3:
            row["state"]["power"] = True
    first = room.submit()
    report = first.response_metadata["office_scene"]
    assert report["verified_writes"] == verified
    assert len(report.get("unverified_members", [])) == missing
    assert all(m["label"] in first.content for m in report.get("unverified_members", []))
    assert room.group_sizes == [4]
    assert room.writes == ["/absolute-lamp-group"] + ([] if fault else ["/room-curtain-turn"] + ["/channel-turn"] * 10)
    assert report["complete"] is (fault is None)
    assert report["at_goal"] == (15 if not fault else 3 if fault == "partial" else 4)
    count = len(room.writes)
    assert room.submit().response_metadata["office_scene"] == report
    assert len(room.writes) == count


def test_scene_group_omits_lamps_already_at_the_goal(employee_room):
    room = employee_room
    room.snapshot["group_lamp_power"] = True
    lamps = [row for row in room.rows.values() if row["product_type"] == 3]
    for index, row in enumerate(lamps):
        row["state"]["power"] = index in (1, 3)
    report = room.submit().response_metadata["office_scene"]
    assert room.group_sizes == [2]
    assert report["complete"] and report["verified_writes"] == 13
    assert room.writes[:2] == ["/absolute-lamp-group", "/room-curtain-turn"]


@pytest.mark.parametrize("fault", ["prior", "prior_foreign", "prior_wrong_member", "prior_ambiguous"])
def test_scene_acknowledged_prior_mismatch_requires_exact_batch_and_child(employee_room, fault):
    from employee_scene_plugin import room_batch

    room = employee_room
    room.snapshot["group_lamp_power"] = True
    room.group_fault = fault
    lamps = [r for r in room.rows.values() if r["product_type"] == 3]
    for lamp in lamps:
        lamp["state"]["power"] = True
    reply = room.submit()
    report = reply.response_metadata["office_scene"]
    assert report["verified_writes"] == 0 and not report["complete"]
    assert all(r["state"]["power"] is True for r in lamps)
    assert ("这批灯的指令未发送" in reply.content) is (fault == "prior")
    with room_batch.database() as db:
        items = [json.loads(row[0]) for row in db.execute("SELECT data FROM batch_items ORDER BY seq")]
    assert len(items) == 4
    if fault == "prior":
        assert report["field_group_status"] == "previous_power_unresolved"
        assert report["blocked_lamp"] == lamps[-1]["display_name"] and report["blocked_lamp"] in reply.content
        assert [item["blocked_here"] for item in items] == [False, False, False, True]
        assert all(item["executed"] is False and item["status"] == "not_dispatched" for item in items)
    else:
        assert "blocked_lamp" not in report and all(item.get("executed") is None for item in items)
    assert room.submit().response_metadata["office_scene"] == report
    assert room.writes == ["/absolute-lamp-group"]


@pytest.mark.parametrize("fault", ["field_pending", "foreign_pending", "missing_executed"])
def test_employee_scene_distinguishes_the_fields_own_pending_receipt(employee_room, fault):
    from employee_scene_plugin import room_batch

    room = employee_room
    room.snapshot["group_lamp_power"] = True
    room.group_fault = fault
    for row in room.rows.values():
        if row["product_type"] == 3:
            row["state"]["power"] = True
    reply = room.submit()
    report = reply.response_metadata["office_scene"]
    assert report["status"] == "requires_review" and report["verified_writes"] == 0
    assert report["at_goal"] == 0 and len(report["unverified_members"]) == 4
    matched = fault == "field_pending"
    assert (report.get("field_group_status") == "pending_reconciliation") is matched
    assert ("现场控制服务已收到这批灯的请求" in reply.content) is matched
    with room_batch.database() as db:
        items = [json.loads(row[0]) for row in db.execute("SELECT data FROM batch_items")]
    assert len(items) == 4
    assert all((item.get("field_group_status") == "pending_reconciliation") is matched for item in items)
    assert all(item.get("executed") is None for item in items)
    assert room.submit().response_metadata["office_scene"] == report
    assert room.writes == ["/absolute-lamp-group"]


@pytest.mark.parametrize("at_final", [True, False])
@pytest.mark.parametrize("offset_us", [-1000, 0, 1])
def test_scene_cannot_use_pre_dispatch_room_observation(employee_room, monkeypatch, at_final, offset_us):
    from employee_scene_plugin import room_scene
    room = employee_room
    if at_final:
        for row in room.rows.values():
            if "power" in row["state"]:
                row["state"]["power"] = False
            if "channel_power" in row["state"]:
                row["state"]["channel_power"] = dict.fromkeys(row["state"]["channel_power"], False)
    # Simulate a reader on a different clock and time spent deciding before dispatch.
    # Each later reply has the right request ID, current field values, and an old timestamp.
    initial = datetime.now(UTC) - timedelta(seconds=2)
    room.sample_time = lambda: (initial + timedelta(microseconds=offset_us if room.writes else 0)).isoformat()
    ticks = iter(range(0, 1_000_000_000, 2_000_000))
    monkeypatch.setattr(room_scene, "perf_counter_ns", lambda: next(ticks))
    result = room.submit()
    report = result.response_metadata["office_scene"]
    assert not report["complete"] and report["observation_order_failed"]
    assert report["status"] == "requires_review" and report["at_goal"] is None
    assert report["verified_writes"] == 1 and len(room.writes) == 1
    assert "final_observed_at" not in report and "采样时间" in result.content
    assert room.submit().response_metadata["office_scene"] == report and len(room.writes) == 1


def test_scene_keeps_original_values_before_first_field_request(employee_room):
    from employee_scene_plugin import room_batch
    room = employee_room
    before_dispatch = []
    def record_running():
        if not before_dispatch:
            with closing(room_batch.database()) as db:
                header = db.execute("SELECT plan,state FROM batches").fetchone()
                items = [json.loads(row[0])["status"] for row in db.execute("SELECT data FROM batch_items")]
                before_dispatch.append((json.loads(header["plan"]), header["state"], items))
    room.on_write = record_running
    result = room.submit().response_metadata["office_scene"]
    running, state, items = before_dispatch[0]
    assert state == "running" and items == ["started"] and "report" not in running
    with closing(room_batch.database()) as db:
        saved = json.loads(db.execute("SELECT plan FROM batches").fetchone()[0])
    assert saved["initial"] == running["initial"] and saved["report"] == result
    assert datetime.fromisoformat(result["final_observed_at"]) > datetime.fromisoformat(saved["initial"]["observed_at"])
    changes = saved["initial"]["changes"]
    assert len(changes) == result["verified_writes"] == 12
    for entry in changes:
        assert set(entry) == {"label", "property", "channel", "before", "goal"}
        assert entry["before"] != entry["goal"] and type(entry["before"]) is type(entry["goal"])
    assert "initial" not in result


def test_scene_does_not_exhaust_its_only_reread_on_the_same_clock_tick(employee_room, monkeypatch):
    from employee_scene_plugin import room_scene
    room = employee_room
    samples, waits = [], []
    origin = datetime.now(UTC)

    def sample_time():
        # Keep the reader's clock on its initial tick until the retry yields.
        if not waits:
            samples.append(len(room.writes))
            return origin.isoformat()
        return datetime.now(UTC).isoformat()

    def advance(delay):
        assert 0.016 <= delay <= 0.025
        waits.append(len(room.writes))
        time.sleep(delay)

    room.sample_time = sample_time
    monkeypatch.setattr(room_scene, "sleep", advance)
    report = room.submit().response_metadata["office_scene"]
    assert samples[-1] == 1 and waits[0] == 1
    assert report["complete"] and report["verified_writes"] == len(room.writes) == 12


def test_scene_repeats_only_the_read_when_source_returns_one_old_sample(employee_room):
    room = employee_room
    stamps = []
    repeated = []
    def sample_time():
        if room.writes and not repeated:
            repeated.append(True)
            return stamps[-1]
        stamps.append(datetime.now(UTC).isoformat())
        return stamps[-1]
    room.sample_time = sample_time
    result = room.submit().response_metadata["office_scene"]
    assert repeated and result["complete"] and "observation_order_failed" not in result
    assert result["verified_writes"] == len(room.writes) == 12


@pytest.mark.parametrize("field_scored", [False, True])
def test_native_room_through_provider_http(employee_room, monkeypatch, field_scored):
    """Point LDM_SCENE_PROVIDER_ROOT at the paired scoring checkout when testing separate releases."""
    root = Path(os.environ.get("LDM_SCENE_PROVIDER_ROOT", Path(__file__).resolve().parents[1]))
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import home_decision_provider as provider
    import httpx
    from langchain_openai import ChatOpenAI

    if not hasattr(provider.Scorer, "score_scene_steps") and "LDM_SCENE_PROVIDER_ROOT" not in os.environ:
        pytest.skip("Paired scene provider required for cross-release HTTP verification")
    scorer = provider.Scorer.__new__(provider.Scorer)
    scorer.args = SimpleNamespace(scene_intent_adapter="fixture")
    calls = []

    def vote(specs, role):
        calls.append((role, len(specs)))
        assert all(state["用户原话"] == "  按之前存的收工场景办吧  " for state, _, _ in specs)
        if role == "scene_intent":
            choices = [True]
        elif "s1" in specs[0][2]:
            choices = ["s1"]
        else:
            actions = {"power": "turn_off", "position_percent": "position", "channel_power": "open_contact"}
            choices = [actions[state["属性"]] for state, _, _ in specs]
        assert all(choice in options for choice, (_, _, options) in zip(choices, specs, strict=True))
        return iter(choices), 4

    scorer.option_votes = vote
    room = employee_room
    with HTTPServer(("127.0.0.1", 0), provider.Handler) as server:
        server.score, server.authorization = scorer, b"Bearer test"
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        errors = []
        try:
            if field_scored:
                room.use_field_curtain(f"http://127.0.0.1:{server.server_port}")
            with httpx.Client(trust_env=False, timeout=5) as client:
                sdk = ChatOpenAI(model=provider.MODEL, base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                 api_key="test", timeout=5, max_retries=0, http_client=client)

                def call(*args, **kwargs):
                    try:
                        return sdk.invoke(*args, **kwargs)
                    except Exception as error:
                        errors.append((type(error).__name__, str(error)))
                        raise

                room.model.invoke.side_effect = call
                reply = room.submit()
        finally:
            server.shutdown()
            worker.join()
    assert not errors, errors
    assert reply.response_metadata.get("office_scene", {}).get("verified_writes") == 12, (calls, reply.content)
    assert reply.response_metadata["office_scene"]["complete"]
    expected = [("scene_intent", 1), ("default", 1), ("default", 12)]
    if field_scored:
        expected += [("scene_intent", 1), ("default", 1), ("default", 1)]
    assert calls == expected

@pytest.mark.parametrize("grant", ["matching", "old_revision", "other_employee", "other_thread"])
def test_direct_scene_uses_registered_scope_without_a_card(employee_room, grant):
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    scope = {**policy}
    revision = entry["revision"]
    if grant == "old_revision":
        revision = "0" * 64
    elif grant == "other_employee":
        scope["actor"] = "another-person"
    elif grant == "other_thread":
        scope["thread"] = "another-thread"
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(scope, entry["id"], revision, entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    first = room.submit()
    assert first.response_metadata["office_scene"]["at_goal"] == 15
    assert len(room.questions) == (0 if grant == "matching" else 1)
    writes = list(room.writes)
    assert writes
    second = room.submit()
    assert second.response_metadata["office_scene"] == first.response_metadata["office_scene"]
    assert room.writes == writes

@pytest.mark.parametrize("purpose, operation", [("rule", "rule"), ("read", "unsupported")])
def test_scene_name_vote_cannot_override_booking_or_query(employee_room, monkeypatch, purpose, operation):
    import employee_scene_plugin as app
    from langchain_core.messages import HumanMessage

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    policy["scene_booking"] = {"timezone": "Asia/Shanghai", "mentor_model": "local/mentor"}
    room.binding.write_text(json.dumps(policy))
    scene, = policy["registered_scenes"]
    raw = f"今天北京时间14点22分执行{scene['name']}" if purpose == "rule" else f"查询{scene['name']}"
    def scene_vote(request, snapshot, text, **kwargs):
        assert text == raw
        return {"action": "run_scene", "target": "scene", "scene_id": scene["id"], "inference_ms": 12}

    def purpose_vote(request, binding, text, message):
        assert text == raw
        return dict(model="home-decision-9b", mode="advice", purpose=purpose, operation=operation,
                    executed=False, inference_ms=7)

    monkeypatch.setattr(app, "score_room", scene_vote)
    monkeypatch.setattr(app, "scoped_advice", purpose_vote)
    result = app.route(SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="clock")]}))
    if purpose == "rule":
        assert isinstance(result, app.office_booking.BookingTurn) and result.raw == raw
    else:
        assert scene["description"] in result.result[0].content
    assert room.writes == []


def enable_catalog_overlap(room):
    policy = json.loads(room.binding.read_bytes())
    policy.update(scene_booking={"timezone": "Asia/Shanghai", "mentor_model": "local/mentor"},
                  property_control=True, room_property_receipts=True,
                  property_web_score_key_file=policy["web_score_key_file"],
                  lamp_kelvin_choices=[2700, 4000, 6500])
    room.binding.write_text(json.dumps(policy))
    return policy


def catalog_response(scene, raw, messages, **extra):
    from langchain_core.messages import AIMessage

    system, original = messages
    assert original.content == raw
    schema, value = system.content.split("\n", 1)
    assert schema == "residential.scene.catalog.v1"
    catalog = json.loads(value)
    assert [x["id"] for x in catalog["scenes"]] == [scene["id"]]
    response = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=8,
                    scene_id=scene["id"], revision=catalog["revision"], action="run_scene")
    return AIMessage(content=json.dumps({**response, **extra}))


@pytest.mark.parametrize("invalid", [
    {"action": "delegate"}, {"action": "turn_on"}, {"revision": "wrong"}, {"scene_id": "not-registered"},
    {"executed": True}, {"inference_ms": True}, {"observed_at": "untrusted"}, {"members": ["fake"]},
])
def test_parallel_scene_rejects_invalid_votes_before_execution(employee_room, invalid):
    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = "  按之前存的收工场景办吧  "
    room.model.invoke.side_effect = lambda messages, **kw: catalog_response(scene, raw, messages, **invalid)
    assert "模型回执" in room.submit().content
    assert room.read_count == 1 and room.model.invoke.call_count == 1
    assert not room.writes and not room.questions


@pytest.mark.parametrize("employee_room", ["catalog_name"], indirect=True)
@pytest.mark.parametrize("change", [
    {}, {"purpose": "unresolved"}, {"purpose": "hold"}, {"scene_id": "foreign"},
    {"revision": "0" * 64}, {"executed": True}, {"model": "other"}, {"inference_ms": True},
    {"inference_ms": -1}, {"execute": True}, {"mode": "execution"}, "malformed", "member_veto",
])
def test_local_name_review_preserves_field_and_member_checks(employee_room, monkeypatch, change):
    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import catalog, direct_approval_key
    from langchain_core.messages import AIMessage, HumanMessage

    room = employee_room
    policy = enable_catalog_overlap(room)
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    raw = entry["name"]
    ctx = Mock()
    room.bad_vote = change == "member_veto"
    delegate = room.model.invoke.side_effect
    reviews = []

    def invoke(messages, **kwargs):
        assert messages[1].content == raw
        schema, payload = messages[0].content.split("\n", 1)
        if schema == "residential.scene.catalog.v1":
            return catalog_response(entry, raw, messages)
        if schema == "residential.scene.name_review.v1":
            assert not room.writes
            reviews.append(json.loads(payload))
            response = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=4,
                            scene_id=entry["id"], revision=catalog(policy)["revision"], purpose="operate")
            if isinstance(change, dict):
                response.update(change)
            return AIMessage(content="{" if change == "malformed" else json.dumps(response))
        return delegate(messages, **kwargs)

    room.model.invoke.side_effect = invoke
    hold = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=7,
                purpose="hold", operation="hold")
    monkeypatch.setattr(app, "scoped_advice", Mock(return_value=hold))
    request = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="local-title")]})
    result = app.route(request, ctx).result[0]
    assert reviews == [{"catalog": catalog(policy), "scene_id": entry["id"]}]
    assert not ctx.model_factory.get_chat_model.called and not room.questions
    if change:
        assert not room.writes
    else:
        assert len(room.writes) == 12 and result.response_metadata["office_scene"]["at_goal"] == 15
        assert "scene_name_model" in result.response_metadata["office_room_timing"]
        app.route(request, ctx)
        assert len(room.writes) == 12 and len(reviews) == 1


@pytest.mark.parametrize("employee_room", ["scene_request"], indirect=True)
@pytest.mark.parametrize("case", [
    "direct", "second_name", "other_title", "relay", "future", "member_conflict", "missing_grant",
    "derived", "unsupported", "bad_actor", "old_revision",
])
def test_combined_scene_vote_preserves_employee_and_member_checks(
        employee_room, paired_scene_service, monkeypatch, case):
    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import direct_approval_key
    from langchain_core.messages import HumanMessage

    room = employee_room
    policy = enable_catalog_overlap(room)
    entry, = policy["registered_scenes"]
    policy["scene_catalog_version"] = 2
    if case != "missing_grant":
        scope = policy if case != "bad_actor" else {**policy, "actor": "someone-else"}
        revision = entry["revision"] if case != "old_revision" else "0" * 64
        policy["direct_scene_approvals"] = {entry["id"]: direct_approval_key(
            scope, entry["id"], revision, entry["description"])}
    room.binding.write_text(json.dumps(policy))
    ingress, scorer, sdk = paired_scene_service
    scorer.args = SimpleNamespace(scene_intent_adapter="fixture", purpose_adapter="fixture")
    if case == "unsupported":
        monkeypatch.setattr(ingress, "RESIDENTIAL_SCHEMAS",
                            ingress.RESIDENTIAL_SCHEMAS - {"residential.scene.catalog.v2"})
    raw = f"  咱们{entry['name']}吧  "
    calls = []
    protocols = []

    def vote(specs, role):
        calls.append((role, len(specs)))
        assert all(raw in state.values() for state, _, _ in specs)
        first = specs[0][2]
        if role == "scene_intent":
            choices = [True]
        elif role == "purpose":
            if len(specs) == 1:
                choices = ["rule" if case == "future" else "operate"]
            elif len(specs) == 4:
                choices = ["operate", "now", "relay" if case == "relay" else "self",
                           "later" if case == "future" else "now"]
            else:
                choices = ["same", "end", "derived" if case == "derived" else "base"]
        elif entry["id"] in first:
            choices = [None if case in {"second_name", "other_title"} else entry["id"]]
        elif "devices" in first:
            choices = ["scene"]
        elif -1 in first:
            choices = [0, 0, -1 if case == "other_title" else 0, "direct", entry["name"], "run", "plain"]
        elif "direct" in first:
            choices = ["direct", entry["name"], "run", "plain"]
        else:
            actions = {"power": "turn_off", "position_percent": "position", "channel_power": "open_contact"}
            choices = [actions[state["属性"]] for state, _, _ in specs]
            if case == "member_conflict":
                choices[-1] = "keep"
        assert all(choice in options for choice, (_, _, options) in zip(choices, specs, strict=True))
        return iter(choices), 3

    def invoke(messages, **kwargs):
        assert messages[1].content == raw
        protocols.append(messages[0].content.split("\n", 1)[0])
        return sdk.invoke(messages, **kwargs)

    scorer.option_votes = vote
    room.model.invoke.side_effect = invoke
    ctx = Mock()
    request = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="combined")]})
    result = app.route(request, ctx)
    expected = ["residential.scene.catalog.v2"]
    if case in {"direct", "second_name", "member_conflict"}:
        expected.append("residential.scene.steps.v1")
    assert protocols == expected, calls
    if case in {"direct", "second_name"}:
        evidence = result.result[0].response_metadata["office_scene"]
        assert evidence["at_goal"] == 15 and evidence["verified_writes"] == 12
        assert len(room.writes) == 12
        app.route(request, ctx)
        assert protocols == expected and len(room.writes) == 12
    else:
        assert not room.writes
    if case == "future":
        assert isinstance(result, app.office_booking.BookingTurn)
    if case == "unsupported":
        assert not calls
    assert not ctx.model_factory.get_chat_model.called and not room.questions


@pytest.mark.parametrize("employee_room", ["scene_request"], indirect=True)
@pytest.mark.parametrize("change", [
    {"purpose": None}, {"purpose": "title"}, {"purpose": "hold"}, {"purpose": []},
    {"revision": "0" * 64}, {"scene_id": "missing"}, {"executed": True}, {"execute": True},
    {"inference_ms": True}, {"model": "other"}, {"action": "delegate", "scene_id": None},
    "missing",
])
def test_combined_scene_turn_rejects_downgrades_and_wrong_receipts(employee_room, change):
    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import catalog
    from langchain_core.messages import AIMessage

    room = employee_room
    directory = catalog(enable_catalog_overlap(room))
    entry, = directory["scenes"]
    raw = f"  咱们{entry['name']}吧  "
    answer = dict(mode="advice", model="home-decision-9b", revision=directory["revision"], action="run_scene",
                  purpose="operate", scene_id=entry["id"], executed=False, inference_ms=5)
    if change == "missing":
        del answer["purpose"]
    else:
        answer.update(change)
    room.model.invoke.side_effect = lambda *a, **kw: AIMessage(content=json.dumps(answer))
    with pytest.raises(ValueError):
        app.initial_scene_vote(SimpleNamespace(model=room.model), raw, directory, combined=True)
    assert room.model.invoke.call_count == 1 and not room.writes


@pytest.mark.parametrize("employee_room", ["scene_request"], indirect=True)
@pytest.mark.parametrize("case", ["direct", "relay", "later", "legacy"])
def test_employee_command_through_ingress_and_provider(employee_room, paired_scene_service, monkeypatch, case):
    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import direct_approval_key
    from langchain_core.messages import HumanMessage

    room = employee_room
    policy = enable_catalog_overlap(room)
    entry, = policy["registered_scenes"]
    policy["local_scene_command_review"] = True
    policy["direct_scene_approvals"] = {entry["id"]: direct_approval_key(
        policy, entry["id"], entry["revision"], entry["description"])}
    room.binding.write_text(json.dumps(policy))
    ingress, scorer, sdk = paired_scene_service
    scorer.args = SimpleNamespace(scene_intent_adapter="fixture", purpose_adapter="fixture")
    if case == "legacy":
        monkeypatch.setattr(ingress, "RESIDENTIAL_SCHEMAS",
                            ingress.RESIDENTIAL_SCHEMAS - {"residential.scene.command_review.v1"})
    raw = f"  咱们{entry['name']}吧  "
    calls = []

    def vote(specs, role):
        calls.append((role, len(specs)))
        assert all(raw in state.values() for state, _, _ in specs)
        if role == "scene_intent":
            choices = [True]
        elif role == "purpose":
            choices = ["hold", "operate", "now", "self", "now"]
            if case == "relay":
                choices[3] = "relay"
            elif case == "later":
                choices[4] = "later"
        elif entry["id"] in specs[0][2]:
            choices = [entry["id"]]
        elif "direct" in specs[0][2]:
            choices = ["direct", entry["name"], "run", "plain"]
        else:
            actions = {"power": "turn_off", "position_percent": "position", "channel_power": "open_contact"}
            choices = [actions[state["属性"]] for state, _, _ in specs]
        assert all(choice in options for choice, (_, _, options) in zip(choices, specs, strict=True))
        return iter(choices), 3

    scorer.option_votes = vote
    room.model.invoke.side_effect = sdk.invoke
    ctx = Mock()
    request = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="through-http")]})
    result = app.route(request, ctx)
    expected = [("scene_intent", 1), ("default", 1), ("default", 4)]
    if case != "legacy":
        expected.append(("purpose", 5))
    if case == "direct":
        expected.extend([("default", 4), ("default", 12)])
        assert result.result[0].response_metadata["office_scene"]["at_goal"] == 15, calls
        assert len(room.writes) == 12
        app.route(request, ctx)
        assert len(room.writes) == 12
    else:
        assert not room.writes
    assert not ctx.model_factory.get_chat_model.called and not room.questions
    assert calls == expected


@pytest.mark.parametrize("employee_room", ["scene_request"], indirect=True)
@pytest.mark.parametrize("change", [
    {}, {"purpose": "unresolved"}, {"purpose": "hold"}, {"purpose": "text"}, {"purpose": "rule"},
    {"scene_id": "foreign"}, {"executed": True}, {"mode": "execution"}, {"model": "other"},
    {"revision": "0" * 64}, {"inference_ms": True}, {"inference_ms": -1}, {"execute": True},
    "malformed", "member_veto", "no_grant",
])
def test_ordered_scene_request_is_bound_to_the_grant_and_cannot_retry_through_the_mentor(
        employee_room, monkeypatch, change):
    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import catalog, direct_approval_key
    from langchain_core.messages import AIMessage, HumanMessage

    room = employee_room
    policy = enable_catalog_overlap(room)
    entry, = policy["registered_scenes"]
    policy["local_scene_command_review"] = True
    if change != "no_grant":
        policy["direct_scene_approvals"] = {entry["id"]: direct_approval_key(
            policy, entry["id"], entry["revision"], entry["description"])}
    room.binding.write_text(json.dumps(policy))
    raw = f"  咱们{entry['name']}吧  "
    ctx = Mock()
    room.bad_vote = change == "member_veto"
    delegate = room.model.invoke.side_effect
    reviews = []

    def invoke(messages, **kwargs):
        assert messages[1].content == raw
        schema, payload = messages[0].content.split("\n", 1)
        if schema == "residential.scene.catalog.v1":
            return catalog_response(entry, raw, messages)
        if schema == "residential.scene.command_review.v1":
            assert not room.writes
            reviews.append(json.loads(payload))
            response = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=4,
                            scene_id=entry["id"], revision=catalog(policy)["revision"], purpose="operate")
            if isinstance(change, dict):
                response.update(change)
            return AIMessage(content="{" if change == "malformed" else json.dumps(response))
        return delegate(messages, **kwargs)

    room.model.invoke.side_effect = invoke
    monkeypatch.setattr(app, "scoped_advice", Mock(side_effect=AssertionError("no generic retry")))
    request = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="local-command")]})
    result = app.route(request, ctx)
    assert reviews == ([] if change == "no_grant" else [{"catalog": catalog(policy), "scene_id": entry["id"]}])
    assert not ctx.model_factory.get_chat_model.called and not room.questions
    if change:
        assert not room.writes
        if change == {"purpose": "rule"}:
            assert isinstance(result, app.office_booking.BookingTurn)
    else:
        output = result.result[0]
        assert len(room.writes) == 12 and output.response_metadata["office_scene"]["at_goal"] == 15
        assert "scene_command_model" in output.response_metadata["office_room_timing"]
        app.route(request, ctx)
        assert len(room.writes) == 12 and len(reviews) == 1


def test_overlapped_scene_still_needs_its_purpose_and_member_votes(employee_room, monkeypatch):
    from threading import Event, get_ident
    import employee_scene_plugin as app

    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = "  按之前存的收工场景办吧  "
    started, selected = Event(), Event()
    caller = get_ident()
    previous_invoke = room.model.invoke.side_effect
    previous_read = app.read_status

    def read(*args, **kwargs):
        if not started.is_set():
            assert get_ident() != caller
            started.set()
            assert selected.wait(3)
        return previous_read(*args, **kwargs)

    def invoke(messages, **kwargs):
        assert get_ident() == caller
        if messages[0].content.startswith("residential.scene.catalog.v1\n"):
            assert started.wait(3)
            selected.set()
            return catalog_response(scene, raw, messages)
        return previous_invoke(messages, **kwargs)

    monkeypatch.setattr(app, "read_status", read)
    intent = Mock(return_value=dict(model="home-decision-9b", mode="advice", purpose="operate",
                                    operation="unsupported", executed=False, inference_ms=5))
    monkeypatch.setattr(app, "scoped_advice", intent)
    room.model.invoke.side_effect = invoke
    result = room.submit()
    assert intent.call_count == 1 and intent.call_args.args[2] == raw
    assert selected.is_set() and "scene_catalog" in result.response_metadata["office_room_timing"]
    assert result.response_metadata["office_scene"]["at_goal"] == 15
    assert [f[0] for f in room.frames] == ["residential.scene.steps.v1"]
    assert len(room.writes) == 12
    saved = list(room.writes)
    room.submit()
    assert room.writes == saved and intent.call_count == 1


def test_parallel_scene_does_not_run_future_booking_early(employee_room, monkeypatch):
    from langchain_core.messages import HumanMessage
    import employee_scene_plugin as app

    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = f"  明天下午四点执行{scene['name']}。 "
    room.model.invoke.side_effect = lambda messages, **kw: catalog_response(scene, raw, messages)
    monkeypatch.setattr(app, "scoped_advice", lambda *args: dict(model="home-decision-9b", mode="advice",
                        purpose="rule", operation="rule", executed=False, inference_ms=7))
    result = app.route(SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="later")]}))
    assert isinstance(result, app.office_booking.BookingTurn) and result.raw == raw
    assert room.read_count == 1 and not room.questions and not room.writes


def test_parallel_scene_delegates_to_original_room_and_preserves_raw_text(employee_room):
    from langchain_core.messages import AIMessage, HumanMessage
    import employee_scene_plugin as app

    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = "  咱们这儿装了哪些东西？\n"
    records = []

    def invoke(messages, **kwargs):
        system, original = messages
        assert original.content == raw
        schema, value = system.content.split("\n", 1)
        records.append(schema)
        if schema == "residential.scene.catalog.v1":
            return catalog_response(scene, raw, messages, action="delegate", scene_id=None)
        assert schema == "residential.room.lamp_goals.v1"
        observation = json.loads(value)
        assert len(observation["devices"]) == len(room.rows)
        assert observation["lamp_kelvin_choices"] == [2700, 4000, 6500]
        return AIMessage(content=json.dumps(dict(model="home-decision-9b", mode="advice", action="list_devices",
                         target="room", inference_ms=30, executed=False, observed_at=observation["observed_at"])))

    room.model.invoke.side_effect = invoke
    req = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="inventory")]})
    response = app.route(req).result[0]
    assert "已登记设备" in response.content
    assert response.response_metadata["office_room_timing"]["room_model_inference_ms"] == 38
    assert records == ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"]
    assert room.read_count == 1 and not room.questions and not room.writes


def test_parallel_catalog_cannot_mask_an_expired_room_observation(employee_room, monkeypatch):
    import employee_scene_plugin as app

    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    room.sample_time = lambda: (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    room.model.invoke.side_effect = lambda msgs, **kw: catalog_response(scene, "  按之前存的收工场景办吧  ", msgs)
    monkeypatch.setattr(app, "scoped_advice", lambda *args: dict(model="home-decision-9b", mode="advice",
                        purpose="operate", operation="unsupported", executed=False, inference_ms=7))
    result = room.submit()
    assert "office_scene" not in result.response_metadata
    assert not room.writes and not room.questions


def test_parallel_disabled_preserves_one_combined_first_call(employee_room, monkeypatch):
    import employee_scene_plugin as app

    room = employee_room
    policy = enable_catalog_overlap(room)
    policy["parallel_scene_read"] = False
    room.binding.write_text(json.dumps(policy))
    monkeypatch.setattr(app, "scoped_advice", lambda *args: dict(model="home-decision-9b", mode="advice",
                        purpose="operate", operation="unsupported", executed=False, inference_ms=7))
    result = room.submit()
    assert result.response_metadata["office_scene"]["at_goal"] == 15
    assert [entry[0] for entry in room.frames] == ["residential.room.with_scenes.v1", "residential.scene.steps.v1"]
    assert "scene_catalog" not in result.response_metadata["office_room_timing"]


@pytest.mark.parametrize("during_read", ["unchanged", "lamp_reached_goal", "lamp_offline", "wrong_vote"])
def test_direct_scene_reconciles_overlapped_score(employee_room, during_read):
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    lamp = next(row for row in room.snapshot["devices"] if row["product_type"] == 3 and row["state"]["power"])
    sample_time, invoke = room.sample_time, room.model.invoke.side_effect
    rendezvous = Barrier(2, timeout=5)
    frames = []

    def sample():
        if room.read_count == 2:
            rendezvous.wait()
            assert not room.writes
            if during_read == "lamp_reached_goal":
                lamp["state"]["power"] = False
            if during_read == "lamp_offline":
                lamp["online"] = False
        return sample_time()

    def model(messages, **kwargs):
        schema, data = messages[0].content.split("\n", 1)
        if schema == "residential.scene.steps.v1":
            frames.append(json.loads(data))
            if len(frames) == 1:
                rendezvous.wait()
        return invoke(messages, **kwargs)

    room.sample_time = sample
    room.model.invoke.side_effect = model
    room.bad_vote = during_read == "wrong_vote"
    report = room.submit().response_metadata["office_scene"]
    if during_read in ("lamp_offline", "wrong_vote"):
        assert report["status"] == "held" and not room.writes
    elif during_read == "unchanged":
        assert report["complete"] and report["selection_score_reused"] and len(frames) == 1
    else:
        assert report["complete"] and report["selection_score_reused"] is False and len(frames) == 2
        assert [s for s in frames[0]["steps"] if s["label"] != lamp["label"]] == frames[1]["steps"]
        assert frames[0]["observed_at"] < frames[1]["observed_at"]
        assert all(path not in ("/absolute-lamp-group", "/absolute-lamp-power") for path in room.writes)


@pytest.mark.parametrize("action", ["help_request", "hold", "future_rule"])
def test_direct_scene_grant_respects_nonexecuting_model_decisions(employee_room, action):
    from langchain_core.messages import AIMessage
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    frames = []

    def nonexecuting(messages, **kwargs):
        frame, _ = messages
        protocol, encoded = frame.content.split("\n", 1)
        frames.append(protocol)
        answer = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=7,
                      observed_at=json.loads(encoded)["room"]["observed_at"], target=None, action=action)
        if action == "help_request":
            answer["topic"] = "other"
        return AIMessage(content=json.dumps(answer))

    room.model.invoke.side_effect = nonexecuting
    reply = room.submit()
    assert reply.content
    assert frames == ["residential.room.with_scenes.v1"]
    assert not room.questions and not room.writes


def test_inventory_can_prepare_only_the_registered_name_without_touching_the_room(employee_room, monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage
    from employee_scene_plugin.office_scene_plan import direct_approval_key
    import employee_scene_plugin as app
    from threading import Event

    room = employee_room
    policy = enable_catalog_overlap(room)
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    raw = "列出这里的设备"
    seen = []
    ready, release = Event(), Event()

    def invoke(messages, **kwargs):
        system, original = messages
        assert original.content == raw
        schema, value = system.content.split("\n", 1)
        seen.append(schema)
        if schema == "residential.scene.catalog.v1":
            return catalog_response(entry, raw, messages, action="delegate", scene_id=None)
        observation = json.loads(value)
        return AIMessage(content=json.dumps(dict(model="home-decision-9b", mode="advice", action="list_devices",
                         target="room", inference_ms=30, executed=False, observed_at=observation["observed_at"])))

    def mentor(messages, **kwargs):
        assert messages[-1]["content"] == entry["name"]
        ready.set()
        assert release.wait(3)
        return AIMessage(content="", tool_calls=[{"id": "1", "name": "start_now", "args": {}}])

    room.model.invoke.side_effect = invoke
    ctx = Mock()
    call = ctx.model_factory.get_chat_model.return_value.bind_tools.return_value.invoke
    call.side_effect = mentor
    req = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="query")]})
    try:
        response = app.route(req, ctx).result[0]
        assert "已登记设备" in response.content
        assert ready.wait(3)
        future, = app.office_booking._PRIMING.values()
    finally:
        release.set()
    assert future.result(timeout=3)
    assert seen == ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"]
    assert call.call_count == 1
    assert room.read_count == 1 and not room.writes and not room.questions
