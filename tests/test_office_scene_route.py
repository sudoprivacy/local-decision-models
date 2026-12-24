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
from threading import Barrier, Event, Thread, local
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_office_scene_plan

site = test_office_scene_plan.site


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
    from employee_scene_plugin import lamp_review
    from employee_scene_plugin import lamp_score_receipt as sig
    from employee_scene_plugin import office_scene_plan as planner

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
    if getattr(request, "param", None) == "panel_exception":
        raw = f"启动{recipe['name']}，不过别动开关面板"
    user = HumanMessage(content=raw, id="fixture-turn")
    model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
    control.model = model
    control.snapshot = snapshot
    control.group_fault = None
    control.group_sizes = []
    control.read_count = 0
    control.timing_header = lambda _: None
    control.read_detail = None
    control.sample_time = lambda: datetime.now(UTC).isoformat()
    control.on_write = None
    control.observe_power = []
    control.stream_lamp = None
    control.lamp_requests = []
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
            control.lamp_requests.append(body)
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
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/prepare-room-identity":
                assert body.keys() == {"actor", "thread", "request_id"}
                assert (body["actor"], body["thread"]) == (policy["actor"], policy["thread"])
                control.probes.append(("prepare", control.read_count, len(control.writes)))
                if control.probe_mode in ("old", "denied"):
                    return self.send_error(404 if control.probe_mode == "old" else 403)
                self.probe_body = body
                self.send_response(204)
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Room-Request", "wrong" if control.probe_mode == "nonce" else body["request_id"])
                self.end_headers()
                return
            if hasattr(self, "probe_body"):
                assert self.path == "/room-property-observation" and body == self.probe_body
                control.probes.append(("consume", control.read_count, len(control.writes)))
                self.close_connection = True
            reply = field(self.path, body)
            if self.path == "/absolute-lamp-turn" and control.stream_lamp is not None:
                control.stream_lamp(self, reply)
                return
            encoded = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            if self.path == "/absolute-lamp-turn":
                control.observe_power.append((reply["message"], self.headers.get("X-Office-Observe-Power")))
                if control.observe_power[-1][1] == "1" and reply["gateway_ack"] is True:
                    self.send_header("X-Office-Power-Ack", "1")
            if self.path == "/room-property-observation":
                header = control.timing_header(control.read_count)
                if header is not None:
                    self.send_header("Server-Timing", header)
                if control.read_detail is not None:
                    self.send_header("X-Office-Read-Timing", control.read_detail)
            self.end_headers()
            self.wfile.write(encoded)

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    binding = tmp_path / "binding.json"
    monkeypatch.setenv("MOSSWORK_LAMP_BINDING", str(binding))
    threaded = independent_contacts or getattr(request, "param", None) == "sample"
    server_class = ThreadingHTTPServer if threaded else HTTPServer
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
            control.submit = lambda booking_context=None, **kw: app.route(
                SimpleNamespace(model=model, state={"messages": [user]}, **kw), booking_context).result[0]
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


@pytest.mark.parametrize("detail,expected", [
    ("node;dur=10, topology;dur=5.12", {"node": 10, "topology": 5.12}),
    ("first_node_interrupted;dur=350, first_topology;dur=23.15, renew;dur=32.6, node;dur=4, topology;dur=3",
     {"first_node_interrupted": 350, "first_topology": 23.15, "renew": 32.6, "node": 4, "topology": 3}),
    ("first_node_interrupted;dur=12, first_topology_interrupted;dur=35, renew;dur=32, node;dur=4, topology;dur=3",
     {"first_node_interrupted": 12, "first_topology_interrupted": 35, "renew": 32, "node": 4, "topology": 3}),
    ("node;dur=1, node;dur=2, topology;dur=5", {}),
    ("node;dur=NaN, topology;dur=4", {}),
    ("node;dur=1, topology;dur=2, extra;dur=3", {}),
    ("node;dur=1, topology;dur=2, first_node;dur=1, first_topology;dur=2, renew;dur=4", {}),
    ("node;dur=1, topology;dur=2, first_node;dur=1, first_node_interrupted;dur=2, renew;dur=4", {}),
    ("first_node_interrupted;dur=6", {}),
    ("node;dur=1," + " " * 256 + "topology;dur=5", {}),
])
def test_optional_read_breakdown_is_not_model_input(employee_room, detail, expected):
    room = employee_room
    room.timing_header = lambda _: "resolve;dur=40, observe;dur=615.26"
    room.read_detail = detail
    room.bad_vote = True
    response = room.submit()
    server = response.response_metadata["office_room_timing"]["room_read_server_ms"]
    assert server == {"resolve": 40, "observe": 615.26, **expected}
    assert room.frames and not room.writes
    assert all("615.26" not in json.dumps(frame) and "interrupted" not in json.dumps(frame)
               for _, frame in room.frames)
    assert "615.26" not in response.content and "interrupted" not in response.content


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
    assert list(execution_units(plan, False)) == [[0, 1, 3], [2, 4, 5], [6], [7]]
    plan["independent_contacts"] = False
    assert list(execution_units(plan, False)) == [[i] for i in range(8)]


def test_contact_schedule_all_initial_states(employee_room):
    from collections import Counter

    from employee_scene_plugin.room_scene import execution_units

    nodes = [1, 1, 2, 2, 3, 4, 5, 5, 6, 6]
    rows = [dict(property="channel_power", goal=False, room_id=1, node_id=n) for n in nodes]
    for mask in range(1 << len(rows)):
        before = [bool(mask & 1 << i) for i in range(len(rows))]
        plan = dict(members=rows, observations=before, independent_contacts=True)
        required = [i for i, value in enumerate(before) if value]
        busy = Counter(nodes[i] for i in required)
        units = list(execution_units(plan, False))
        assert len(units) == max((len(required) + 2) // 3, max(busy.values(), default=0))
        assert all(1 <= len(group) <= 3 and len({nodes[i] for i in group}) == len(group) for group in units)
        schedule = [i for group in units for i in group]
        assert sorted(schedule) == required
        for n in busy:
            assert [i for i in schedule if nodes[i] == n] == [i for i in required if nodes[i] == n]
        plan["independent_contacts"] = False
        assert list(execution_units(plan, False)) == [[i] for i in required]


@pytest.mark.parametrize("employee_room", ["independent_contacts"], indirect=True)
@pytest.mark.parametrize("fault", ["none", "expired", "lost_ack", "drift"])
def test_scene_wave_order_preserves_members_votes_and_replay(employee_room, monkeypatch, fault):
    import employee_scene_plugin as app
    from employee_scene_plugin import room_batch

    room = employee_room
    for row in room.rows.values():
        state = row["state"]
        if "power" in state:
            state["power"] = False
        if "position_percent" in state:
            state.update(position_percent=50, target_position_percent=50)
    calls = []
    initial = {}
    original_fresh = app.room_sample_current

    def fresh(sample):
        # Expire the first score between waves, after all three workers reached the field.
        if fault in ("expired", "drift") and len(calls) >= 3 and sample.get("observed_at") == initial.get("time"):
            return False
        return original_fresh(sample)

    def contact(label, channel):
        if not calls:
            initial["time"] = next(f["observed_at"] for name, f in room.frames if name == "residential.scene.steps.v1")
        calls.append((label, channel))
        return fault == "lost_ack" and label == "双路继电器1" and channel == 1

    sample_time = room.sample_time

    def sample():
        if fault == "drift" and calls:
            room.rows["开关面板4"]["state"]["channel_power"]["2"] = False
        return sample_time()

    monkeypatch.setattr(app, "room_sample_current", fresh)
    room.on_contact = contact
    room.sample_time = sample
    report = room.submit().response_metadata["office_scene"]
    successful = fault in ("none", "expired")
    assert report["complete"] is successful
    assert report["verified_writes"] == (10 if successful else 2 if fault == "lost_ack" else 3)
    assert len(calls) == len(set(calls)) == (10 if successful else 3)
    units = report["field_units"]
    assert [u["members"] for u in units] == ([3, 3, 3, 1] if successful else [3])
    assert sum(u["verified"] for u in units) == report["verified_writes"]
    assert all(u["property"] == "channel_power" and u["elapsed_ms"] >= 0 for u in units)
    frames = [f for name, f in room.frames if name == "residential.scene.steps.v1"]
    if fault == "expired":
        assert len(frames) == 2
        assert frames[1]["steps"] == [s for s in frames[0]["steps"] if (s["label"], s["channel"]) not in calls[:3]]
    else:
        assert len(frames) == 1
    with closing(room_batch.database()) as db:
        items = db.execute("SELECT code,seq,data FROM batch_items").fetchall()
        assert len(items) == len(calls)
        for code, seq, raw in items:
            receipt = json.loads(raw)
            assert receipt["message"] == room_batch.child_id(code, seq)
            if receipt["status"] == "contact_observed":
                step = frames[0]["steps"][seq - 5]
                assert (receipt["label"], receipt["channel"]) == (step["label"], step["channel"])
    assert room.submit().response_metadata["office_scene"] == report
    assert len(calls) == (10 if successful else 3)


@pytest.mark.parametrize("employee_room", ["independent_contacts"], indirect=True)
def test_scene_expiry_during_wave_stops_and_reconciles_without_resending(employee_room, monkeypatch):
    import employee_scene_plugin as app
    from employee_scene_plugin import room_batch

    room = employee_room
    for row in room.rows.values():
        state = row["state"]
        if "power" in state:
            state["power"] = False
        if "position_percent" in state:
            state.update(position_percent=50, target_position_percent=50)
    original_fresh = app.room_sample_current
    original_write = app.execute_room_contact
    worker = local()
    arrived = Event()
    calls, rejected = [], []
    order = iter(range(3))

    def contact(label, channel):
        calls.append((label, channel))
        if len(calls) == 2:
            arrived.set()
        return False

    def checked(*args, **kwargs):
        worker.stale = next(order) == 2
        try:
            if worker.stale:
                assert arrived.wait(5)
            return original_write(*args, **kwargs)
        finally:
            worker.stale = False

    def fresh(sample):
        if getattr(worker, "stale", False):
            rejected.append(True)
            return False
        return original_fresh(sample)

    monkeypatch.setattr(app, "execute_room_contact", checked)
    monkeypatch.setattr(app, "room_sample_current", fresh)
    room.on_contact = contact
    report = room.submit().response_metadata["office_scene"]
    assert rejected == [True]
    assert report["complete"] is False and report["status"] == "requires_review"
    assert report["verified_writes"] == 2 and report["at_goal"] == 7
    assert len(calls) == len(set(calls)) == 2
    unit, = report["field_units"]
    assert (unit["members"], unit["verified"]) == (3, 2)
    missing, = report["unverified_members"]
    assert (missing["label"], missing["channel"]) not in calls
    with closing(room_batch.database()) as db:
        statuses = [json.loads(data)["status"] for data, in db.execute("SELECT data FROM batch_items")]
        assert sorted(statuses) == ["contact_observed", "contact_observed", "unverified"]
    assert room.submit().response_metadata["office_scene"] == report
    assert len(calls) == 2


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

def direct_fixture(room):
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    return policy, dict(scene_id=entry["id"], plan_revision=entry["revision"], description=entry["description"])


@pytest.mark.parametrize("employee_room", ["sample"], indirect=True)
@pytest.mark.parametrize("case", ["ok", "old", "absent", "wrong", "lost", "wrong_child", "duplicate", "drift",
                                  "no_ack", "stale", "disabled", "drain", "no_thread"])
def test_scene_overlaps_only_verified_lamp_readback(employee_room, monkeypatch, case):
    from hashlib import sha256
    from threading import Event

    import employee_scene_plugin as app

    room = employee_room
    policy, _ = direct_fixture(room)
    monkeypatch.setattr(app, "_identity_enabled", lambda _: True)
    monkeypatch.setattr(app, "_start_identity", lambda *args: None)
    digest = sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if case != "disabled":
        room.binding.with_name("office-lamp-baseline.txt").write_text("baseline-v1 " + digest)
    for label, row in room.rows.items():
        state = row["state"]
        if "power" in state:
            state.update(power=label == "device-3", color_temperature_kelvin=4100)
        if "channel_power" in state:
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)
    room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.drift = case == "drift"
    read = Event()
    before_final, requested, stamps = [], [], []
    marker = b'{"stage":"power_sample"}\n'
    overlap = case in ("ok", "lost", "wrong_child", "duplicate", "drift", "stale")

    def sampled():
        if room.writes:
            read.set()
        stamps.append(stamps[0] if case == "stale" and len(stamps) == 2 else datetime.now(UTC).isoformat())
        return stamps[-1]

    def stream(handler, reply):
        requested.append(handler.headers.get("X-Office-Observe-Sample"))
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json" if case == "old" else "application/x-ndjson")
        if case != "no_ack":
            handler.send_header("X-Office-Power-Ack", "1")
        handler.end_headers()
        if case not in ("old", "absent", "disabled", "drain"):
            handler.wfile.write(marker if case != "wrong" else b'{"stage":"unknown"}\n')
            handler.wfile.flush()
        before_final.append(read.wait(4) if overlap else read.is_set())
        if case == "lost":
            return
        if case == "wrong_child":
            reply["message"] += "-other"
        if case == "duplicate":
            handler.wfile.write(marker)
        handler.wfile.write(json.dumps(reply).encode() + (b"" if case == "old" else b"\n"))

    if case == "no_thread":
        submit = app.ThreadPoolExecutor.submit

        def limited(self, fn, *a, **kw):
            if fn.__name__ == "sample_room":
                raise RuntimeError("cannot schedule read")
            return submit(self, fn, *a, **kw)

        monkeypatch.setattr(app.ThreadPoolExecutor, "submit", limited)
    room.sample_time = sampled
    room.stream_lamp = stream
    events = []
    runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=case == "drain"), stream_writer=events.append)
    report = room.submit(runtime=runtime).response_metadata["office_scene"]
    assert requested == ([None] if case in ("disabled", "drain") else ["1"])
    assert before_final == [overlap]
    assert report["complete"] is (case in ("ok", "old", "absent", "disabled", "drain", "no_thread", "stale"))
    assert report["verified_writes"] == int(report["complete"] or case == "drift")
    assert not any(event.get("stage") == "power_sample" for event in events)
    if case in ("ok", "drift", "stale"):
        assert room.read_count == (4 if case == "stale" else 3)
        assert report["final_observed_at"] == stamps[-1]
        assert any("overlap_ms" in r.get("server_ms", {}) for r in report["room_reads"])
    room.submit(runtime=runtime)
    assert len(room.writes) == 1


def test_direct_scene_claim_is_committed_before_batch_and_replay(employee_room, monkeypatch):
    import employee_scene_plugin as app
    from employee_scene_plugin import lamp_review, room_power_history

    room = employee_room
    policy, _ = direct_fixture(room)
    runs, statements = [], []
    claim, execute = lamp_review.claim_direct_scene, app.execute_scene

    def traced(*args):
        connection = args[-1]
        connection.set_trace_callback(statements.append)
        try:
            return claim(*args)
        finally:
            connection.set_trace_callback(None)

    def checked(request, binding, message, text, history, proposal, **kwargs):
        assert not room.writes
        with room_power_history.open_turn() as db:
            row = lamp_review.lookup(policy, message, connection=db)
            assert row["status"] == "claimed"
            assert json.loads(row["offer"]) == dict(scene=proposal, direct_scene=True,
                                                     raw_digest=lamp_review.raw_digest(text))
        runs.append(message)
        return execute(request, binding, message, text, history, proposal, **kwargs)

    monkeypatch.setattr(lamp_review, "claim_direct_scene", traced)
    monkeypatch.setattr(app, "execute_scene", checked)
    report = room.submit().response_metadata["office_scene"]
    assert report["complete"] and room.writes and not room.questions
    before = room.writes.copy()
    assert room.submit().response_metadata["office_scene"] == report
    assert room.writes == before and len(runs) == 1
    assert statements.count("COMMIT") == 1
    assert not any("UPDATE reviews" in s for s in statements)


@pytest.mark.parametrize("mismatch", ["text", "employee", "thread", "message", "revision", "description",
                                      "grant", "existing", "read", "completed", "not_interactive"])
def test_direct_scene_claim_requires_new_matching_turn(employee_room, mismatch, monkeypatch):
    from employee_scene_plugin import lamp_review, room_power_history

    policy, proposal = direct_fixture(employee_room)
    message, text = "current", "execute synthetic scene"
    with room_power_history.open_turn() as db:
        assert room_power_history.begin(policy, message, text, connection=db) is None
        assert lamp_review.lookup(policy, message, connection=db) is None
        if mismatch == "existing":
            lamp_review.lookup(policy, message, offer={"scene": proposal, "raw_digest": lamp_review.raw_digest(text)},
                               connection=db)
        if mismatch in ("read", "completed"):
            event = "read" if mismatch == "read" else None
            assert room_power_history.finish(policy, message, event, connection=db, expected_status=event or "boundary")
        if mismatch == "not_interactive":
            monkeypatch.setattr(lamp_review, "interactive", lambda: False)
        if mismatch == "revision":
            proposal["plan_revision"] = "obsolete"
        if mismatch == "description":
            proposal["description"] += " changed"
        if mismatch == "grant":
            policy["direct_scene_approvals"].clear()
        if mismatch in ("employee", "thread"):
            policy["actor" if mismatch == "employee" else "thread"] = "other"
        before = db.execute("SELECT * FROM reviews").fetchall()
        assert not lamp_review.claim_direct_scene(policy, "other" if mismatch == "message" else message, proposal,
                                                 "changed" if mismatch == "text" else text, db)
        assert db.execute("SELECT * FROM reviews").fetchall() == before


def test_direct_scene_one_winner_across_connections(employee_room):
    from concurrent.futures import ThreadPoolExecutor

    from employee_scene_plugin import lamp_review, room_power_history

    policy, proposal = direct_fixture(employee_room)
    with room_power_history.open_turn() as db:
        room_power_history.begin(policy, "key", "intent", connection=db)
        assert lamp_review.lookup(policy, "key", connection=db) is None
    ready = Barrier(2, timeout=5)

    def claim():
        with room_power_history.open_turn() as db:
            ready.wait()
            return lamp_review.claim_direct_scene(policy, "key", proposal, "intent", db)

    with ThreadPoolExecutor(2) as workers:
        results = [workers.submit(claim) for _ in range(2)]
        assert sorted(task.result(timeout=10) for task in results) == [False, True]


@pytest.mark.parametrize("fault", ["insert", "commit", "expired", "backward"])
def test_direct_scene_store_failure_never_reaches_field(employee_room, monkeypatch, fault):
    import sqlite3

    from employee_scene_plugin import lamp_review, room_power_history

    room = employee_room
    policy, _ = direct_fixture(room)
    claim = lamp_review.claim_direct_scene

    def failing(*args):
        db = args[-1]
        if fault in ("insert", "commit"):
            def authorizer(op, name, *rest):
                if ((fault == "commit" and op == sqlite3.SQLITE_TRANSACTION and name == "COMMIT")
                        or (fault == "insert" and op == sqlite3.SQLITE_INSERT and name == "reviews")):
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            db.set_authorizer(authorizer)
        else:
            after = 301 if fault == "expired" else -1
            monkeypatch.setattr(lamp_review, "time", SimpleNamespace(time=iter([0, after]).__next__))
        try:
            return claim(*args)
        finally:
            db.set_authorizer(None)

    monkeypatch.setattr(lamp_review, "claim_direct_scene", failing)
    assert "office_scene" not in room.submit().response_metadata
    assert not room.writes and not room.questions
    with room_power_history.open_turn() as db:
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone() == (0,)
        assert db.execute("SELECT status FROM room_power_history").fetchone() == ("boundary",)


def test_direct_scene_stop_during_plan_never_falls_through_to_review(employee_room, monkeypatch):
    from employee_scene_plugin import lamp_review, room_scene

    room = employee_room
    direct_fixture(room)
    control = SimpleNamespace(drain_requested=False)
    prepare = room_scene.offer_and_frame

    def stopping(*args):
        result = prepare(*args)
        control.drain_requested = True
        return result

    monkeypatch.setattr(room_scene, "offer_and_frame", stopping)
    response = room.submit(runtime=SimpleNamespace(control=control))
    assert "没有发送设备指令" in response.content
    assert not room.writes and not room.questions
    assert lamp_review.lookup(json.loads(room.binding.read_bytes()), "fixture-turn") is None


@pytest.mark.parametrize("fault", ["cancel", "new_registration", "wrong_model"])
def test_direct_scene_context_changed_during_commit(employee_room, monkeypatch, fault):
    from employee_scene_plugin import lamp_review

    room = employee_room
    policy, _ = direct_fixture(room)
    claim = lamp_review.claim_direct_scene
    control = SimpleNamespace(drain_requested=False)

    def changed(*args):
        assert claim(*args)
        if fault == "cancel":
            control.drain_requested = True
        elif fault == "new_registration":
            policy["direct_scene_approvals"].clear()
            room.binding.write_text(json.dumps(policy))
        else:
            room.model.model_name = "unregistered"
        return True

    monkeypatch.setattr(lamp_review, "claim_direct_scene", changed)
    response = room.submit(runtime=SimpleNamespace(control=control))
    assert "没有发送设备指令" in response.content
    assert not room.writes and not room.questions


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


@pytest.mark.parametrize("template,limited", [
    ("打开{}模式，窗帘别动", True), ("执行{}，开关保持原样", True),
    ("打开{}模式二", False), ("另一个场景，窗帘别动", False),
])
def test_scene_clarification_explains_unrepresented_device_only_after_vote(employee_room, template, limited):
    import employee_scene_plugin as app
    from langchain_core.messages import HumanMessage

    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = template.format(scene["name"])
    room.model.invoke.side_effect = lambda messages, **kw: catalog_response(
        scene, raw, messages, action="clarify_scene", scene_id=None)
    user = HumanMessage(content=raw, id="partial-clarify")
    answer = app.route(SimpleNamespace(model=room.model, state={"messages": [user]})).result[0]
    assert f"「{scene['name']}」" in answer.content and scene["revision"] not in answer.content
    assert ("这次没有发送指令" if limited else "本次没有执行") in answer.content
    assert ("额外" in answer.content or "具体设备" in answer.content) is limited
    assert not room.questions and not room.writes and not room.frames
    assert room.read_count == room.model.invoke.call_count == 1


def test_ambiguous_scene_shows_registered_name_without_suggesting_a_write_was_made(employee_room):
    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = "  按之前存的收工场景办吧  "
    room.model.invoke.side_effect = lambda messages, **kw: catalog_response(
        scene, raw, messages, action="clarify_scene", scene_id=None)
    reply = room.submit()
    assert f"「{scene['name']}」" in reply.content and "本次没有执行" in reply.content
    assert scene["revision"] not in reply.content and "单独发送" in reply.content
    # The middleware consumes the read event privately. Replaying this turn
    # must take the stored read path without calling the model or field again.
    assert "room_power_event" not in reply.additional_kwargs
    assert "已处理，未改变设备" in room.submit().content
    assert room.read_count == 1 and room.model.invoke.call_count == 1
    assert not room.writes and not room.questions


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
@pytest.mark.parametrize("variant", [
    "ok", "disabled", "operate", "unresolved", "read", "member_veto", "other_turn", "missing", "foreign",
    "executed", "bad_time", "another_revision", "unasked", "extra", "missing_review", "booking",
])
def test_title_checks_leave_room_steps_and_write_verification_in_place(employee_room, monkeypatch, variant):
    import hashlib

    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import direct_approval_key
    from langchain_core.messages import AIMessage, HumanMessage

    room = employee_room
    policy = enable_catalog_overlap(room)
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    room.binding.with_name("office-lamp-history-read.txt").write_text("notice-v1 " + digest)
    if variant != "disabled":
        monkeypatch.setenv("MOSSWORK_OFFICE_TITLE_CHECKS", "v1")
    else:
        monkeypatch.delenv("MOSSWORK_OFFICE_TITLE_CHECKS", raising=False)
    title = entry["name"]
    room.bad_vote = variant == "member_veto"
    original = room.model.invoke.side_effect
    seen = []
    purpose = variant if variant in ("operate", "read") else "hold"
    common = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=4)

    def invoke(messages, **kwargs):
        assert messages[1].content == title
        schema, payload = messages[0].content.split("\n", 1)
        frame = json.loads(payload)
        seen.append(schema)
        if schema == "residential.scene.catalog.v1":
            assert not room.writes
            assert "office_turn" in frame
            if variant == "disabled":
                assert "office_title_checks" not in frame
                return catalog_response(entry, title, messages)
            assert frame["office_title_checks"] == "v1"
            if variant == "missing":
                return catalog_response(entry, title, messages)
            check = dict(common, purpose="operate", scene_id=entry["id"], revision=frame["revision"])
            second = dict(common, purpose=purpose, operation="hold" if purpose == "hold" else "other")
            checks = dict(office_turn=frame["office_turn"], purpose=second,
                          name_review=check if purpose == "hold" else None)
            if variant == "unresolved":
                check["purpose"] = "unresolved"
            if variant == "other_turn":
                checks["office_turn"] = "foreign"
            if variant == "foreign":
                check["scene_id"] = "foreign"
            if variant == "executed":
                second["executed"] = True
            if variant == "bad_time":
                check["inference_ms"] = True
            if variant == "another_revision":
                check["revision"] = "c" * 64
            if variant == "unasked":
                second["purpose"] = "read"
            if variant == "extra":
                checks["approved"] = True
            if variant == "missing_review":
                checks["name_review"] = None
            return catalog_response(entry, title, messages, title_checks=checks)
        if variant == "disabled" and schema == "residential.request.purpose.v1":
            return AIMessage(content=json.dumps(dict(common, purpose="hold", operation="hold")))
        if variant == "disabled" and schema == "residential.scene.name_review.v1":
            return AIMessage(content=json.dumps(dict(common, scene_id=entry["id"], purpose="operate",
                                                    revision=frame["catalog"]["revision"])))
        assert schema == "residential.scene.steps.v1" and "title_checks" not in payload
        return original(messages, **kwargs)

    room.model.invoke.side_effect = invoke
    if variant == "booking":
        monkeypatch.setattr(app.office_booking, "after_room_score", lambda *a, **kw: app.chat_reply("pending"))
    ctx = Mock()
    req = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=title, id="title-checks")]})
    answer = app.route(req, ctx).result[0]
    assert seen.count("residential.scene.catalog.v1") == 1 and room.read_count >= 1
    assert not ctx.model_factory.get_chat_model.called and not room.questions
    if variant in ("ok", "disabled", "operate"):
        assert len(room.writes) == 12 and answer.response_metadata["office_scene"]["at_goal"] == 15
        assert len(seen) == (4 if variant == "disabled" else 2)
        assert seen[-1] == "residential.scene.steps.v1"
        app.route(req, ctx)
        assert len(room.writes) == 12
    else:
        assert not room.writes and len(seen) == (2 if variant == "member_veto" else 1)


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


@pytest.mark.parametrize("employee_room", ["catalog_name"], indirect=True)
@pytest.mark.parametrize("case", ["direct", "review", "hold", "query", "rule", "veto", "error", "stale_identity",
                                  "changed_intent", "different_frame", "drain", "changed_room", "busy", "all_done",
                                  "multi", "wrong_model", "lost_ack", "pending_booking",
                                  "in_flight", "drain_during_steps", "changed_binding", "late_graph",
                                  "join_review", "join_hold", "join_cancel", "join_late",
                                  "join_ticket", "join_ticket_cancel", "join_replaced"])
def test_early_scene_steps_are_advice_for_one_graph_turn(employee_room, monkeypatch, case):
    exercise_scene_offer(employee_room, monkeypatch, case)


@pytest.mark.parametrize("employee_room", ["catalog_name"], indirect=True)
@pytest.mark.parametrize("mode,case", [
    ("new", "direct"), ("new", "review"), ("new", "changed_room"), ("old", "direct"),
    ("new", "hold"), ("new", "query"), ("new", "rule"), ("new", "drain"),
    ("new", "pending_booking"), ("new", "veto"), ("denied", "denied"), ("nonce", "nonce"),
    ("new", "multi"), ("new", "all_done"),
])
def test_scene_room_identity_is_optional_and_never_grants_a_write(employee_room, monkeypatch, mode, case):
    import employee_scene_plugin as app

    room = employee_room
    room.probes = []
    room.probe_mode = mode
    monkeypatch.setattr(app, "_room_identity_enabled", lambda _: True)
    exercise_scene_offer(room, monkeypatch, case)
    assert room.probes == ([] if case in ("query", "rule", "multi", "all_done") else [("prepare", 1, 0)] + (
        [("consume", 1, 0)] if mode == "new" and case in ("direct", "review", "changed_room", "veto") else []))
    assert len(room.writes) == (2 if case == "multi" else int(case in ("direct", "review")))


def exercise_scene_offer(employee_room, monkeypatch, case):
    from concurrent.futures import Future
    from time import perf_counter

    import employee_scene_plugin as app
    from employee_scene_plugin import lamp_review, room_power_history
    from employee_scene_plugin.office_scene_plan import catalog
    from langchain_core.messages import AIMessage

    room = employee_room
    enable_catalog_overlap(room)
    policy, _ = direct_fixture(room)
    entry, = policy["registered_scenes"]
    raw = entry["name"]
    context = Mock()
    runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=False), stream_writer=lambda _: None)
    monkeypatch.setattr(app, "_history_read_mode", lambda *a, **kw: "overlap")
    room_power_history.record_read(policy, "other", "query")
    lamp_review.lookup(policy, "other")
    for label, row in room.rows.items():
        state = row["state"]
        if "power" in state:
            state.update(power=case != "all_done" and label == "device-3", color_temperature_kelvin=4100)
        if "channel_power" in state:
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)
    if case not in ("multi", "drain_during_steps"):
        room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.bad_vote = case == "veto"
    room.no_ack = case == "lost_ack"
    previous = room.model.invoke.side_effect
    calls = []
    selecting = True
    message = "fixture-turn"
    entered, reread = Event(), Event()
    handoff = case.startswith("join_")
    racing = case in ("in_flight", "drain_during_steps", "changed_binding")
    hints = []

    def record_hint(bound, child, control, delay):
        assert bound == policy and control is runtime.control
        assert room.read_count == 1 and not room.writes
        hints.append((child, delay))

    monkeypatch.setattr(app, "_identity_enabled", lambda _: True)
    monkeypatch.setattr(app, "_start_identity", record_hint)
    if racing:
        original_sample_time = room.sample_time

        def field_time():
            if room.read_count == 2:
                assert not room.writes
                reread.set()
            return original_sample_time()

        room.sample_time = field_time

    def model(messages, **kw):
        schema, encoded = messages[0].content.split("\n", 1)
        assert messages[1].content == raw
        common = dict(model="home-decision-9b", mode="advice", inference_ms=7, executed=False)
        if schema == "residential.request.purpose.v1":
            if handoff:
                return AIMessage(content=json.dumps(dict(common, purpose="hold", operation="other")))
            purpose = {"review": "hold", "hold": "hold", "query": "read", "rule": "rule"}.get(case, "operate")
            return AIMessage(content=json.dumps(dict(common, purpose=purpose, operation="other")))
        if schema == "residential.scene.name_review.v1":
            if handoff:
                entered.set()
                assert reread.wait(4)
            return AIMessage(content=json.dumps(dict(common, scene_id=entry["id"], revision=catalog(policy)["revision"],
                                                     purpose="hold" if case in ("hold", "join_hold") else "operate")))
        assert schema == "residential.scene.steps.v1"
        calls.append((selecting, encoded))
        if racing:
            entered.set()
            assert reread.wait(4)
            if case == "drain_during_steps":
                runtime.control.drain_requested = True
            if case == "changed_binding":
                room.binding.write_text(json.dumps(dict(policy, actor="updated")))
        if case == "error":
            raise ValueError("model failed")
        return previous(messages, **kw)

    room.model.invoke.side_effect = model
    sampled = app.read_status(policy, room=True, room_properties=True)
    vote = dict(mode="advice", model="home-decision-9b", revision=catalog(policy)["revision"], executed=False,
                action="run_scene", scene_id=entry["id"], inference_ms=8)
    observed, future = Future(), Future()
    now = perf_counter()
    observed.set_result((policy, room.model, raw, sampled, now))
    future.set_result((policy, room.model, raw, (sampled, vote), {}, {}, now, now))
    early = app._early_read
    early.slot = runtime.control, message, future, observed
    if case == "busy":
        room_power_history.begin(policy, "interleaved", raw)
    if handoff:
        # Hold the actual name review while the employee graph accepts
        # the observation. Only one worker may start a steps invocation.
        original = early.take
        ticket = SimpleNamespace(recent_ids=lambda: ("other",), power=SimpleNamespace(cancel=Event()))
        pending = SimpleNamespace(ticket=ticket, future=future) if case.startswith("join_ticket") else None
        release = Event()
        stage = Event()
        import threading
        source = threading.get_ident()

        def take(*args, **kw):
            pair = original(*args, **kw)
            assert pair and kw["offers"]
            if case == "join_cancel":
                runtime.control.drain_requested = True
            if case == "join_ticket_cancel":
                ticket.power.cancel.set()
            if case == "join_replaced":
                early.slot = (object(), "another", Future(), Future())
            reread.set()
            if case == "join_late":
                assert stage.wait(4)
            else:
                worker.join(4)
                assert not worker.is_alive()
                if case in ("join_ticket_cancel", "join_replaced"):
                    assert not calls
            return pair

        if case == "join_late":
            from employee_scene_plugin import room_scene
            make_offer = room_scene.offer_and_frame

            def slow_offer(*args):
                if threading.get_ident() != source:
                    stage.set()
                    assert release.wait(4)
                return make_offer(*args)
            monkeypatch.setattr(room_scene, "offer_and_frame", slow_offer)
        monkeypatch.setattr(early, "take", take)
        worker = Thread(target=early._offer, args=(early.slot, [], True, pending))
        worker.start()
        assert entered.wait(4)
        assert not calls and not room.writes
        try:
            result = room.submit(runtime=runtime, booking_context=context)
        finally:
            release.set()
            worker.join(4)
        assert not worker.is_alive() and not room.questions
        if case in ("join_hold", "join_cancel"):
            assert not calls and not room.writes and not hints
            return
        report = result.response_metadata["office_scene"]
        assert report["complete"] and report["at_goal"] == 15
        assert len(room.writes) == len(calls) == report["verified_writes"] == 1
        expected_delay = .015 if case in ("join_review", "join_ticket") else .045
        assert hints == [(room.observe_power[0][0], expected_delay)]
        if case in ("join_review", "join_ticket"):
            assert report["timings_ms"]["member_score_overlap"] > 0
        else:
            if case == "join_late":
                assert stage.is_set()
            assert "member_score_overlap" not in report["timings_ms"]
        return
    if racing:
        worker = Thread(target=early._offer, args=(early.slot, [], True))
        worker.start()
        assert entered.wait(4)
    else:
        if case == "late_graph":
            # A handoff while the read-only plan is being built prevents a
            # second model call. The original foreground path owns the score.
            from employee_scene_plugin import room_scene
            offer = room_scene.offer_and_frame

            def handoff(*args):
                result = offer(*args)
                early.slot = None
                return result

            monkeypatch.setattr(room_scene, "offer_and_frame", handoff)
        early._offer(early.slot, [], True)
        if case == "late_graph":
            assert not calls and early.advice[3].steps is None
            return
    assert not room.writes and not room.questions and room.read_count == 1
    if case == "busy":
        assert early.advice is None and not calls
        return
    assert app._can_prepare(policy, message)
    selecting = False
    assert len(calls) == int(case not in ("hold", "query", "rule", "all_done"))
    if calls:
        assert calls[0][0] and json.loads(calls[0][1])["observed_at"] == sampled["observed_at"]
    if case == "changed_room":
        room.rows["device-3"]["state"]["power"] = False
    if case == "drain":
        runtime.control.drain_requested = True
    if case == "pending_booking":
        monkeypatch.setattr(app.office_booking, "after_room_score", lambda *a, **kw: app.chat_reply("pending"))
    if case in ("stale_identity", "different_frame", "changed_intent", "wrong_model"):
        outcome = early.advice[3]
        parts = list(outcome.steps)
        parts[{"wrong_model": 0, "stale_identity": 1, "changed_intent": 2, "different_frame": 3}[case]] = "other"
        outcome.steps = tuple(parts)
    if case == "rule":
        assert not calls and early.advice[3].steps is None
        return
    result = room.submit(runtime=runtime, booking_context=context)
    if racing:
        worker.join(4)
        assert reread.is_set() and not worker.is_alive()
    if case in ("direct", "review", "in_flight"):
        assert hints == [(room.observe_power[0][0], .045 if racing else .015)]
    elif case in ("multi", "all_done", "drain", "pending_booking", "hold", "query"):
        assert not hints
    elif case == "changed_room":
        assert len(hints) == 1 and hints[0][1] == .015
    elif case == "error":
        assert len(hints) == 1 and hints[0][1] == .045
    if case in ("direct", "review", "multi", "all_done", "changed_room", "in_flight"):
        assert "office_scene" in result.response_metadata, (result.content, result.response_metadata)
        report = result.response_metadata["office_scene"]
        assert report["complete"] and report["at_goal"] == 15
        assert len(room.writes) == (2 if case == "multi" else 0 if case in ("all_done", "changed_room") else 1)
        if case != "all_done":
            assert report["timings_ms"]["member_score_overlap"] > 0
            assert report["selection_score_reused"] is (case != "changed_room")
    elif case == "lost_ack":
        assert len(room.writes) == 1 and not result.response_metadata["office_scene"]["complete"]
    else:
        assert not room.writes
    assert not context.model_factory.get_chat_model.called
    assert not room.questions and all(early for early, _ in calls)
    saved = list(room.writes)
    if saved:
        room.submit(runtime=runtime, booking_context=context)
        assert room.writes == saved and len(calls) == 1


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
    import employee_scene_plugin as app
    from langchain_core.messages import HumanMessage

    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = f"  明天下午四点执行{scene['name']}。 "
    room.model.invoke.side_effect = lambda messages, **kw: catalog_response(scene, raw, messages)
    monkeypatch.setattr(app, "scoped_advice", lambda *args: dict(model="home-decision-9b", mode="advice",
                        purpose="rule", operation="rule", executed=False, inference_ms=7))
    result = app.route(SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="later")]}))
    assert isinstance(result, app.office_booking.BookingTurn) and result.raw == raw
    assert room.read_count == 1 and not room.questions and not room.writes


def test_fixed_scope_conflict_after_both_model_votes_is_replayable(employee_room):
    import asyncio
    from unittest.mock import AsyncMock

    import employee_scene_plugin as app
    from langchain_core.messages import AIMessage, HumanMessage
    from octop.infra.cron.manager import CronCreateSpec

    if not {"request_key", "origin_thread_id"} <= CronCreateSpec.__dataclass_fields__.keys():
        pytest.skip("requires thread-bound native cron")
    room = employee_room
    policy = enable_catalog_overlap(room)
    scene, = policy["registered_scenes"]
    raw = f"  打开{scene['name']}模式，窗帘别动  "
    trace = []

    def invoke(messages, **kwargs):
        system, original = messages
        assert original.content == raw
        schema, value = system.content.split("\n", 1)
        trace.append(schema)
        if schema == "residential.scene.catalog.v1":
            return catalog_response(scene, raw, messages, action="delegate", scene_id=None)
        return AIMessage(content=json.dumps(dict(
            model="home-decision-9b", mode="advice", action="future_rule", target=None,
            inference_ms=5, executed=False, observed_at=json.loads(value)["observed_at"])))

    room.model.invoke.side_effect = invoke
    listing = AsyncMock(return_value="[]")
    req = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="scope")]},
                          tools=[SimpleNamespace(name="cronjob_list", ainvoke=listing)])
    turn = app.route(req)
    assert trace == ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"]
    assert turn.delegated_revision == app.office_booking.catalog(policy)["revision"]
    cfg = dict(configurable=dict(user=policy["actor"], thread_id=policy["thread"], agent_id="test", session_key="a"))
    ctx = Mock()
    for _ in range(2):
        answer = asyncio.run(app.office_booking._handle(turn, req, ctx, cfg)).result[0]
        assert "整套场景" in answer.content and "没有新增预约" in answer.content
    listing.assert_awaited_once()
    ctx.model_factory.get_chat_model.assert_not_called()
    assert room.read_count == 1 and not room.writes and not room.questions


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("result", [None, "unavailable", {}, {"devices": []}])
def test_no_progress_for_an_unavailable_room(employee_room, monkeypatch, parallel, result):
    import employee_scene_plugin as app

    policy = enable_catalog_overlap(employee_room)
    policy["parallel_scene_read"] = parallel
    writer = Mock()
    request = SimpleNamespace(runtime=SimpleNamespace(stream_writer=writer))
    monkeypatch.setattr(app, "initial_scene_vote", lambda *_: None)
    monkeypatch.setattr(app, "read_status", lambda *args, **kwargs: result)
    snapshot, _ = app.first_room_read(request, policy, "查看", {}, {}, with_history=True)
    assert snapshot is result
    writer.assert_not_called()


@pytest.mark.parametrize("parallel", [False, True])
def test_broken_progress_stream_does_not_repeat_an_observation(employee_room, monkeypatch, parallel):
    import employee_scene_plugin as app

    policy = enable_catalog_overlap(employee_room)
    policy["parallel_scene_read"] = parallel
    writer = Mock(side_effect=OSError("stream closed"))
    request = SimpleNamespace(runtime=SimpleNamespace(stream_writer=writer))
    read = Mock(return_value={"devices": [{"label": "sample"}]})
    choose = Mock(return_value={"action": "delegate"})
    monkeypatch.setattr(app, "initial_scene_vote", choose)
    monkeypatch.setattr(app, "read_status", read)
    snapshot, vote = app.first_room_read(request, policy, "查看", {}, {}, with_history=True)
    assert snapshot is read.return_value
    assert vote is (choose.return_value if parallel else None)
    assert choose.call_count == int(parallel)
    read.assert_called_once()
    writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
    assert not employee_room.writes


@pytest.mark.parametrize("enabled", [True, False])
def test_parallel_scene_delegates_to_original_room_and_preserves_raw_text(employee_room, enabled):
    import hashlib

    import employee_scene_plugin as app
    from employee_scene_plugin import office_scene_plan
    from langchain_core.messages import AIMessage, HumanMessage

    room = employee_room
    policy = enable_catalog_overlap(room)
    scene, = policy["registered_scenes"]
    raw = "  咱们这儿装了哪些东西？\n"
    records = []
    turns = []
    marker = room.binding.with_name("office-lamp-history-read.txt")
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    marker.write_text("paired-v1 " + (digest if enabled else "0" * 64))
    os.utime(marker, (time.time() - 1,) * 2)
    assert bool(app._history_read_mode(policy, paired_only=True)) == enabled

    def invoke(messages, **kwargs):
        system, original = messages
        assert original.content == raw
        schema, value = system.content.split("\n", 1)
        turns.append(json.loads(value).get("office_turn"))
        assert "extra_body" not in kwargs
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
    writer = Mock()
    req = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=raw, id="inventory")]},
                          runtime=SimpleNamespace(stream_writer=writer))
    response = app.route(req).result[0]
    assert "已登记设备" in response.content
    writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
    assert response.response_metadata["office_room_timing"]["room_model_inference_ms"] == 38
    assert records == ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"]
    if enabled:
        assert len(turns[0]) == 32 and turns[0] == turns[1] and turns[0] not in str(response)
        vote = app.initial_scene_vote(req, raw, office_scene_plan.catalog(policy), paired=True)
        assert turns[2] != turns[0] and turns[2] not in json.dumps(vote)
    else:
        assert turns == [None, None]
    os.utime(marker, (time.time() - 601,) * 2)
    assert not app._history_read_mode(policy, paired_only=True)
    assert room.read_count == 1 and not room.questions and not room.writes


def test_scene_turn_is_transport_only_in_native_sdk(employee_room):
    import employee_scene_plugin as app
    import httpx
    from employee_scene_plugin import office_scene_plan
    from langchain_openai import ChatOpenAI

    captured = []
    catalog = office_scene_plan.catalog(enable_catalog_overlap(employee_room))
    answer = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=8, scene_id=None,
                  revision=catalog["revision"], action="delegate")

    def respond(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "synthetic", "model": "home-decision-9b", "created": 1, "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(answer)},
                         "finish_reason": "stop"}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOpenAI(model="home-decision-9b", api_key="test", base_url="http://127.0.0.1:1/v1",
                           http_client=client, max_retries=0, extra_body={"unrelated": 42})
        req = SimpleNamespace(model=model)
        vote = app.initial_scene_vote(req, " first ", catalog, paired=True)
        app.initial_scene_vote(req, "second", catalog)
    first, second = captured
    assert "office_turn" not in first and "office_turn" not in json.dumps(second)
    assert first["unrelated"] == second["unrelated"] == 42
    assert first["messages"][1]["content"] == " first "
    assert json.loads(first["messages"][0]["content"].split("\n", 1)[1]) == {**catalog, "office_turn": vote.turn}
    assert not employee_room.writes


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


@pytest.mark.parametrize("case", ["one", "multi", "at_goal", "no_ack", "drift", "bad_vote", "draining", "disabled"])
def test_scene_single_lamp_child_hint_and_ack_stream(employee_room, monkeypatch, case):
    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    for row in room.rows.values():
        state = row["state"]
        if "power" in state:
            state["power"] = row["label"] == "device-3" and case != "at_goal"
        if "channel_power" in state:
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)
    if case != "multi":
        room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.no_ack = case == "no_ack"
    room.bad_vote = case == "bad_vote"
    room.drift = case == "drift"
    events, hints = [], []
    runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=case == "draining"),
                              stream_writer=events.append)
    monkeypatch.setattr(app, "_identity_enabled", lambda _: case != "disabled")
    monkeypatch.setattr(app, "_start_identity", lambda _, child, control, delay: hints.append((child, control, delay)))
    response = room.submit(runtime=runtime)
    report = response.response_metadata["office_scene"]
    assert report["complete"] is (case not in ("no_ack", "bad_vote", "drift"))
    assert len(room.writes) == (0 if case in ("bad_vote", "at_goal") else 2 if case == "multi" else 1)
    if case in ("multi", "at_goal", "draining", "disabled"):
        assert not hints
    else:
        assert len(hints) == 1 and hints[0][1:] == (runtime.control, .045)
        if room.writes:
            assert hints[0][0] == room.observe_power[0][0]
    if room.writes:
        assert room.observe_power[0][1] == (None if case == "multi" else "1")
    ack = {"kind": "device_progress", "stage": "power_ack"}
    assert events.count(ack) == int(case in ("one", "drift", "draining", "disabled"))
    assert "power_ack" not in response.content
    before = room.writes[:], hints[:], events.count(ack)
    room.submit(runtime=runtime)
    assert (room.writes, hints, events.count(ack)) == before


@pytest.mark.parametrize("case", ["stable", "already_changed", "different_lamp", "unavailable", "invalid_vote"])
def test_scene_identity_overlaps_real_recheck_but_cannot_select_a_write(employee_room, monkeypatch, case):
    import employee_scene_plugin as app
    from employee_scene_plugin import room_batch

    room = employee_room
    direct_fixture(room)
    for label, row in room.rows.items():
        state = row["state"]
        if "power" in state:
            state["power"] = label == "device-3"
        if "channel_power" in state:
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)
    room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.bad_vote = case == "invalid_vote"
    runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=False), stream_writer=lambda event: None)
    claims, hints, reads, frames = [], [], [], []
    claim = room_batch.start_confirmed
    clock, invoke = room.sample_time, room.model.invoke.side_effect

    def claimed(*args):
        code = claim(*args)
        if code:
            claims.append(code)
        return code

    def hint(policy, child, control, delay):
        assert len(claims) == 1 and room.read_count == 1 and not room.writes
        assert control is runtime.control and delay == .045
        hints.append(child)

    def sample():
        if room.read_count == 2:
            reads.append(len(hints))
            if case == "unavailable":
                room.rows["device-3"]["online"] = False
            if case in ("already_changed", "different_lamp"):
                room.rows["device-3"]["state"]["power"] = False
            if case == "different_lamp":
                room.rows["device-1"]["state"]["power"] = True
        return clock()

    def score(messages, **kwargs):
        protocol, data = messages[0].content.split("\n", 1)
        if protocol == "residential.scene.steps.v1":
            assert len(hints) == 1
            frame = json.loads(data)
            assert set(frame) == {"scene", "revision", "observed_at", "steps"}
            frames.append(frame)
        return invoke(messages, **kwargs)

    room.sample_time = sample
    room.model.invoke.side_effect = score
    monkeypatch.setattr(room_batch, "start_confirmed", claimed)
    monkeypatch.setattr(app, "_identity_enabled", lambda _: True)
    monkeypatch.setattr(app, "_start_identity", hint)
    report = room.submit(runtime=runtime).response_metadata["office_scene"]
    assert reads == [1] and len(hints) == 1
    assert frames[0]["steps"][0]["label"] == "device-3"
    if case in ("invalid_vote", "unavailable"):
        assert report["status"] == "held" and not room.writes
    elif case == "already_changed":
        assert report["complete"] and not room.writes and not report["selection_score_reused"]
    else:
        assert report["complete"] and len(room.writes) == 1
        assert (hints[0] == room.observe_power[0][0]) is (case == "stable")
        assert report["selection_score_reused"] is (case == "stable")
        if case == "different_lamp":
            assert len(frames) == 2 and frames[1]["steps"][0]["label"] == "device-1"


@pytest.mark.parametrize("case", ["primary", "named", "disabled", "multi", "bad_vote", "missing_state", "lost_ack"])
def test_only_interactive_single_change_scene_binds_latest_lamp_sample(employee_room, monkeypatch, case):
    from hashlib import sha256

    import employee_scene_plugin as app
    from employee_scene_plugin import lamp_score_receipt as sig
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    # The fixture uses an ephemeral port. Exercise the actual installation
    # digest check after the endpoint and identity precondition.
    monkeypatch.setattr(app, "_identity_enabled", lambda _: True)
    digest = sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    marker = room.binding.with_name("office-lamp-baseline.txt")
    marker.write_text("baseline-v1 " + ("0" * 64 if case == "disabled" else digest))
    target = "device-1" if case == "primary" else "device-3"
    for label, row in room.rows.items():
        state = row["state"]
        if "power" in state:
            state.update(power=label == target, color_temperature_kelvin=4100)
        if "channel_power" in state:
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)
    if case != "multi":
        room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.bad_vote = case == "bad_vote"
    room.no_ack = case == "lost_ack"
    samples = []

    def sampled():
        if room.read_count == 2:
            current = room.rows[target]["state"]
            current["brightness_percent"] = 71
            if case == "missing_state":
                del current["color_temperature_kelvin"]
        samples.append(datetime.now(UTC).isoformat())
        return samples[-1]

    room.sample_time = sampled
    report = room.submit().response_metadata["office_scene"]
    if case in ("missing_state", "bad_vote"):
        assert not room.writes and not report["complete"]
        return
    assert report["complete"] is (case != "lost_ack")
    body, = room.lamp_requests
    if case in ("disabled", "multi"):
        assert "baseline" not in body
        return
    assert report["selection_score_reused"]
    assert len(samples) == 3 and report["final_observed_at"] == samples[-1]
    context = sig.lamp_context(policy["actor"], policy["thread"], body["message"], body["text"],
                               body.get("target_handle"))
    signed = sig.verify_lamp_baseline(policy["web_score_key_file"], context, body["advice"], body["baseline"])
    assert body["advice"]["lamp_name"] == target
    assert (signed["observed_at"], signed["brightness"], signed["kelvin"]) == (samples[1], 71, 4100)
    assert samples[0] != samples[1]
    assert report["verified_writes"] == int(case != "lost_ack")
    room.submit()
    assert len(room.lamp_requests) == 1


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
    from employee_scene_plugin.office_scene_plan import direct_approval_key
    from langchain_core.messages import AIMessage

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


@pytest.mark.parametrize("case,topic,action,expected", [
    ("named", "other", "help_request", "关闭 4 盏灯、1 幅窗帘调到 50%、断开 10 路触点"),
    ("changed", "other", "help_request", "暂时无法核对"),
    ("unrelated", "other", "help_request", "哪台设备"),
    ("two", "other", "help_request", "多个场景"),
    ("named", "lamp", "help_request", "哪盏灯"),
    ("named", None, "hold", "保持设备现状"),
])
def test_scene_help_renders_registered_targets_only_after_a_help_vote(employee_room, case, topic, action, expected):
    import employee_scene_plugin as app
    from langchain_core.messages import AIMessage, HumanMessage

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    text = "解释一下Ｆｉｘｔｕｒｅ SCENE。" if case != "unrelated" else "如何操作？"
    if case == "changed":
        entry["revision"] = "f" * 64
    elif case == "two":
        policy["registered_scenes"].append(dict(entry, id="second", name="演示预设"))
        text += "还有演示预设呢？"
    room.binding.write_text(json.dumps(policy))

    def model_reply(messages, **kwargs):
        system, user = messages
        assert user.content == text
        protocol, encoded = system.content.split("\n", 1)
        assert protocol == "residential.room.with_scenes.v1"
        result = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=7,
                      observed_at=json.loads(encoded)["room"]["observed_at"], target=None, action=action)
        if topic:
            result["topic"] = topic
        return AIMessage(content=json.dumps(result))

    room.model.invoke.side_effect = model_reply
    request = SimpleNamespace(model=room.model, state={"messages": [HumanMessage(content=text, id="scene-help")]})
    reply = app.route(request).result[0]
    assert expected in reply.content
    assert ("10 路触点" in reply.content) == (case == "named" and topic == "other")
    assert not room.questions and not room.writes and room.model.invoke.call_count == 1


def test_inventory_can_prepare_only_the_registered_name_without_touching_the_room(employee_room, monkeypatch):
    from threading import Event

    import employee_scene_plugin as app
    from employee_scene_plugin.office_scene_plan import direct_approval_key
    from langchain_core.messages import AIMessage, HumanMessage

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


@pytest.mark.parametrize("words", [
    "麻烦直接开一下{}这个场景，别动开关面板",
    "双路继电器３不用开，先执行{}",
    "执行{}，保留 Device-２",
    "执行{}，device 4 一起操作",
    "切到{}，灯保持现状",
    "启用{}，唯独帘子别拉",
    "请运行{}，但继电器保持现状",
    "开关别动，运行{}",
])
def test_device_override_is_checked_after_the_original_scene_vote(employee_room, monkeypatch, words):
    import employee_scene_plugin as app
    from langchain_core.messages import HumanMessage

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    raw = words.format(entry["name"])
    calls = []

    def vote(request, snapshot, text, *args, **kwargs):
        calls.append(text)
        return {"action": "run_scene", "target": "scene", "scene_id": entry["id"],
                "revision": kwargs["catalog"]["revision"], "inference_ms": 12}

    monkeypatch.setattr(app, "score_initial_room", vote)
    user = HumanMessage(content=raw, id="panel-exception")
    result = app.route(SimpleNamespace(model=room.model, state={"messages": [user]}))
    assert calls == [raw]
    assert "这次没有发送指令" in result.result[0].content
    assert not room.questions and not room.writes and not room.frames


@pytest.mark.parametrize("purpose", ["operate", "hold"])
def test_scene_cannot_drop_switch_exception_on_either_purpose_vote(employee_room, monkeypatch, purpose):
    import employee_scene_plugin as app
    from langchain_core.messages import HumanMessage

    room = employee_room
    scene, = enable_catalog_overlap(room)["registered_scenes"]
    raw = f"现在就切换成{scene['name']}，谢谢你，不要调整任何一个开关"
    room.model.invoke.side_effect = lambda messages, **kw: catalog_response(scene, raw, messages)
    second = Mock(return_value=dict(model="home-decision-9b", mode="advice", purpose=purpose,
                                    operation="channel_write" if purpose == "operate" else "hold",
                                    executed=False, inference_ms=7))
    mentor = Mock(return_value=True)
    monkeypatch.setattr(app, "scoped_advice", second)
    monkeypatch.setattr(app.office_booking, "confirm_scene_now", mentor)
    msg = HumanMessage(content=raw, id="switch-class")
    result = app.route(SimpleNamespace(model=room.model, state={"messages": [msg]}))
    assert "这次没有发送指令" in result.result[0].content
    assert second.call_args.args[2] == raw
    mentor.assert_not_called()
    assert room.model.invoke.call_count == 1 and not room.questions and not room.writes


def test_scene_scope_checks_only_present_device_classes_outside_the_title(employee_room):
    from employee_scene_plugin.office_scene_plan import scene_scope_issue

    room = {"devices": [{"product_type": 13, "label": "墙面１"}]}
    title = "开关夜间模式"
    assert scene_scope_issue(title, f"打开{title}吧", room) is None
    assert scene_scope_issue(title, f"执行{title}，但开关保持现状", room)
    assert scene_scope_issue(title, f"执行{title}，保留帘子", room) is None
    room["devices"].append({"product_type": 6, "label": "电机１"})
    assert scene_scope_issue(title, f"执行{title}，保留帘子", room)


def test_scene_title_may_itself_include_room_device_names(employee_room):
    from employee_scene_plugin.office_scene_plan import scene_scope_issue

    room = employee_room
    room.rows["device-1"]["display_name"] = "台灯"
    room.rows["device-5"]["label"] = "客厅帘幕1"
    title = "台灯与开关面板夜间模式"
    assert scene_scope_issue(title, f"替我运行{title}吧", room.snapshot) is None
    for extra in ("台灯", "开关面板", "客厅帘幕", "客厅帘幕１", "双路继电器2"):
        assert scene_scope_issue(title, f"替我运行{title}吧，除了{extra}", room.snapshot)


@pytest.mark.parametrize("employee_room", ["panel_exception"], indirect=True)
def test_old_scene_offer_rechecks_separate_device_before_dispatch(employee_room, monkeypatch):
    from employee_scene_plugin import office_scene_plan as planner

    room = employee_room
    original = planner.scene_scope_issue
    calls = []

    def check(title, raw, snapshot):
        calls.append(raw)
        if len(calls) == 1:
            return None  # Before upgrade this offer was allowed.
        return original(title, raw, snapshot)

    monkeypatch.setattr(planner, "scene_scope_issue", check)
    reply = room.submit()
    assert len(calls) == 2 and calls[0] == calls[1]
    assert reply.response_metadata["office_scene"]["device_reference_conflict"]
    assert "没有发送指令" in reply.content
    assert not room.writes
    assert room.submit().response_metadata["office_scene"] == reply.response_metadata["office_scene"]
    assert not room.writes

@pytest.mark.parametrize("case", ["success", "drift", "wrong_parent", "no_ack", "legacy", "declined", "multi", "ledger"])
def test_scene_releases_dashboard_after_its_only_power_ack(employee_room, monkeypatch, case):
    import asyncio

    from employee_scene_plugin import power_delivery as delivery
    from employee_scene_plugin import room_power_history
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    for row in room.rows.values():
        state = row["state"]
        if "power" in state:
            state["power"] = row["label"] == "device-3"
        if "channel_power" in state:
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)
    if case != "multi":
        room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.no_ack = case == "no_ack"
    room.drift = case == "drift"
    room.timing_header = lambda _: "probe;dur=6.3, resolve;dur=9, observe;dur=50"
    runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=False), stream_writer=lambda _: None)
    offers = []
    release = Event()
    original = delivery.scene_ack

    def hold(*args):
        original(*args)
        if case in ("success", "drift", "ledger", "declined"):
            assert release.wait(5)

    monkeypatch.setattr(delivery, "scene_ack", hold)
    if case == "ledger":
        monkeypatch.setattr(room_power_history, "finish", lambda *a, **kw: False)

    def offer(message, name, goal, future, **options):
        offers.append((message, name, goal, future, options))
        if case == "declined":
            release.set()
            return False
        return True

    offer.supports_power_query = True
    offer.supports_scene_query = case != "legacy"

    async def exercise():
        identity = (policy["actor"], policy["thread"], "wrong" if case == "wrong_parent" else "fixture-turn")
        ticket = delivery.PowerTurn(identity, offer, asyncio.Event(), offer_group=lambda *_: False)
        dash = delivery.DashboardPower()
        try:
            out = await dash.route(ticket, lambda *_: room.submit(runtime=runtime), None, None)
            if case in ("success", "drift", "ledger"):
                assert dash.busy() and dash.single == identity and len(offers) == 1
                message, name, goal, future, options = offers[0]
                assert message == "fixture-turn" and goal is False and future is ticket.result
                assert options == {"allow_queries": True, "scene": (entry["name"], 15)}
                msg, = out.result
                assert name in msg.content and entry["name"] in msg.content and "已完成" not in msg.content
                assert msg.additional_kwargs["office_power_ack_for"] == message
                assert msg.response_metadata["office_room_timing"]["room_read_server_ms"]["probe"] == 6.3
            else:
                assert len(offers) == int(case == "declined")
                assert "office_scene" in out.response_metadata
                if case == "declined":
                    assert out.response_metadata["office_scene"]["status"] == "verified"
                    assert "已完成" in out.content and not dash.busy()
        finally:
            release.set()
            await dash.wait()
        assert ticket.result.result() is (case in ("success", "declined"))
        assert len(room.writes) == (2 if case == "multi" else 1)

    asyncio.run(exercise())


@pytest.mark.parametrize("case", [
    "lux", "motion", "changed", "other_sensor", "offline", "wrong_stamp", "lamp", "write", "failed",
    "wrong_turn", "new_history", "drain", "expired", "released", "changed_model", "device_scope",
    "approval", "no_evidence", "old_evidence", "null_value", "duplicate", "changed_text", "bad_outcome",
])
def test_sensor_followup_joins_a_finishing_scene(employee_room, monkeypatch, case):
    """Hold the real signed loopback scene after its ACK until the next vote is in flight."""
    import asyncio

    import employee_scene_plugin as app
    from employee_scene_plugin import power_delivery as delivery
    from employee_scene_plugin import room_power_history as history
    from employee_scene_plugin.office_scene_plan import direct_approval_key

    room = employee_room
    policy = json.loads(room.binding.read_bytes())
    entry, = policy["registered_scenes"]
    policy["direct_scene_approvals"] = {
        entry["id"]: direct_approval_key(policy, entry["id"], entry["revision"], entry["description"])
    }
    room.binding.write_text(json.dumps(policy))
    for row in room.rows.values():
        state = row["state"]
        if "power" in state:
            state["power"] = row["label"] == "device-3"
        if "channel_power" in state:
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)
        if row["product_type"] == 138:
            state.update(illuminance_lux=None if case == "null_value" else 57, motion_detected=False)
    room.rows["device-5"]["state"].update(position_percent=50, target_position_percent=50)
    room.drift = case == "failed"
    settle, scoring, waiting, respond = Event(), Event(), Event(), Event()
    original = delivery.scene_ack

    def pause(*args):
        original(*args)
        assert settle.wait(6)

    def score(request, sample, text, vote, **kwargs):
        assert text == question
        scoring.set()
        assert respond.wait(6)
        return dict(target="device-3" if case == "lamp" else "device-12", executed=False,
                    action={"motion": "read_motion", "write": "turn_on"}.get(case, "read_lux"),
                    observed_at="wrong" if case == "wrong_stamp" else sample["observed_at"])

    question = "查一下移动情况" if case == "motion" else "查一下照度"
    monkeypatch.setattr(delivery, "scene_ack", pause)
    offer = Mock(return_value=True, supports_power_query=True, supports_scene_query=True)
    factory = SimpleNamespace(get_chat_model=Mock(return_value=room.model))
    mw = app.LampTurn(SimpleNamespace(model_factory=factory))

    async def run():
        runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=False), stream_writer=Mock())
        actor, thread = policy["actor"], policy["thread"]
        ticket = delivery.PowerTurn((actor, thread, "fixture-turn"), offer, asyncio.Event(), offer_group=Mock())
        close = None
        try:
            ack = await mw.power.route(ticket, lambda *_: room.submit(runtime=runtime), None, None)
            assert mw.power.busy() and ticket.scene and len(room.writes) == 1
            monkeypatch.setattr(app, "_history_read_mode", lambda *a, **kw: "overlap")
            monkeypatch.setattr(app, "_parallel_read", lambda *a: True)
            monkeypatch.setattr(app, "initial_scene_vote", lambda *a, **kw: {"action": "delegate"})
            vote = Mock(side_effect=score)
            monkeypatch.setattr(app, "score_initial_room", vote)
            close = mw.prepare_read_before_history(actor, thread, "next", question, "home-decision-9b")
            assert callable(close)
            join = mw._followup.scored

            def joining(*args):
                waiting.set()
                return join(*args)

            mw._followup.scored = joining
            messages = [app.HumanMessage(content="test", id="fixture-turn"), ack.result[0],
                        app.HumanMessage(content=question, id="next")]
            req = SimpleNamespace(model=room.model, state={"messages": messages}, runtime=runtime)
            await mw.abefore_agent(req.state, runtime)
            await mw.abefore_model(req.state, runtime)
            fallback = Mock(return_value=app.chat_reply("new observation"))
            monkeypatch.setattr(app, "route", fallback)
            task = asyncio.create_task(mw.awrap_model_call(req, None))
            assert await asyncio.to_thread(scoring.wait, 3)
            assert await asyncio.to_thread(waiting.wait, 2)
            if case in ("changed", "other_sensor"):
                room.rows["device-13" if case == "other_sensor" else "device-12"]["state"]["illuminance_lux"] = 58
            if case == "offline":
                room.rows["device-12"]["online"] = False
            settle.set()
            assert await asyncio.wait_for(asyncio.shield(ticket.result), 3) is (case != "failed")
            if case == "approval":
                room.binding.write_text(json.dumps(dict(policy, room_advice=False)))
            if case == "no_evidence":
                ticket.scene_sensors = None
            if case == "old_evidence":
                ticket.scene_sensors = ("2001-01-01T00:00:00+00:00", ticket.scene_sensors[1])
            if case == "duplicate":
                assert history.record_read(policy, "next", question) is None
            if case == "changed_text":
                messages[-1].content = "不要查了"
            if case == "bad_outcome":
                ticket.confirmed = False
            if case == "wrong_turn":
                ticket.identity = (actor, thread, "other")
            if case == "new_history":
                assert history.begin(policy, "later", "test") is None
                assert history.finish(policy, "later", None, expected_status="boundary")
            if case == "drain":
                runtime.control.drain_requested = True
            if case == "expired":
                monkeypatch.setattr(app, "room_sample_current", lambda _: False)
            if case == "released":
                close()
            if case == "changed_model":
                req.model = Mock()
            if case == "device_scope":
                from employee_scene_plugin import office_scene_plan
                monkeypatch.setattr(office_scene_plan, "device_scope_issue", lambda *a: "conflict")
            respond.set()
            msg, = (await asyncio.wait_for(task, 3)).result
            assert len(room.writes) == 1
            vote.assert_called_once()
            if case in ("lux", "motion"):
                fallback.assert_not_called()
                assert ("57 勒克斯" if case == "lux" else "未检测到移动") in msg.content
                assert msg.response_metadata["office_room_timing"]["followup_scene_revalidated"] == 1
                assert history.begin(policy, "next", question) == "read"
            elif case == "duplicate":
                assert history.begin(policy, "next", question) == "read"
                assert "57 勒克斯" not in msg.content
            else:
                assert app._can_prepare(policy, "next")
                if case == "failed":
                    assert "仍待核对" in msg.content
                elif case == "drain":
                    assert "停止" in msg.content
                else:
                    assert msg.content == "new observation"
                    fallback.assert_called_once()
        finally:
            respond.set()
            settle.set()
            if close:
                close()
            await mw.power.wait()

    asyncio.run(run())
