"""Native employee middleware and signed field HTTP with an isolated, stateful room."""

import importlib.util
import json
import os
import sys
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
    trial = getattr(request, "param", None)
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
    if trial:
        raw = trial["text"]
        policy.update(room_inventory_plans=True, curtain_positions=[0, 50, 75, 100])
        aliases = trial.get("aliases", ("壁灯1", "阅读灯", "壁灯2", "吊灯"))
        for i, name in enumerate(aliases, 1):
            key_label = f"device-{i}"
            rows[key_label]["display_name"] = name
            rows[key_label]["state"]["power"] = trial.get("initial_power", False)
            snapshot["lamp_bindings"][name] = snapshot["lamp_bindings"].pop(key_label)
    user = HumanMessage(content=raw, id="fixture-turn")
    model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
    control.model = model

    def invoke(messages, **kwargs):
        system, original = messages
        assert original.content == raw
        protocol, data = system.content.split("\n", 1)
        frame = json.loads(data)
        control.frames.append((protocol, frame))
        answer = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=8)
        if protocol == "residential.room.inventory_plan.v1":
            assert trial is not None
            answer.update(target="room", action="propose_plan", steps=trial["steps"], observed_at=frame["observed_at"])
        elif protocol == "residential.room.with_scenes.v1" and trial is not None:
            answer.update(target="device-1", action=trial.get("initial_action", "turn_on"),
                          observed_at=frame["room"]["observed_at"])
        elif protocol == "residential.room.with_scenes.v1":
            answer.update(target="scene", action="run_scene", scene_id=recipe["id"],
                          revision=frame["catalog"]["revision"], observed_at=frame["room"]["observed_at"])
        else:
            assert protocol == "residential.scene.steps.v1"
            actions = {"power": "turn_off", "position_percent": "position", "channel_power": "open_contact"}
            votes = [dict(s, action=("turn_on" if s["goal"] else "turn_off")
                          if s["property"] == "power" else actions[s["property"]]) for s in frame["steps"]]
            if control.bad_vote:
                votes[-1]["action"] = "keep"
            answer.update(scene_id=frame["scene"]["id"], revision=frame["revision"], observed_at=frame["observed_at"],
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
            if control.drift and control.writes:
                snapshot["devices"][0]["state"]["brightness_percent"] = 55
            return dict(snapshot, observed_at=datetime.now(UTC).isoformat(), request_id=body["request_id"])
        assert body["text"] == raw
        control.writes.append(path)
        if path == "/scene-curtain-request":
            return control.field_curtain(body)
        args = [body[k] for k in ("actor", "thread", "message", "text")]
        advice = body["advice"]
        receipt = dict(message=body["message"], environment="fixture", executed=True, gateway_ack=True,
                       model_action=advice["model_action"])
        if path == "/absolute-lamp-turn":
            label = advice["lamp_name"]
            sig.verify_named(key, advice, sig.lamp_context(*args, body.get("target_handle")), label)
            goal = advice["model_action"] == "turn_on"
            row, = (r for r in rows.values() if r.get("display_name") == label)
            row["state"]["power"] = goal
            receipt.update(status="power_observed", requested_power=goal, power_after=goal,
                           lamp_name=label, target_handle=body.get("target_handle"))
        elif path == "/room-curtain-turn":
            sig.verify_room_curtain(key, advice, sig.curtain_context(*args, digest), "device-5")
            goal = advice["proposed_position"]
            rows["device-5"]["state"].update(position_percent=goal, target_position_percent=goal)
            receipt.update(status="position_observed", requested_position=goal, position_after=goal, target_after=goal,
                           position_before=advice["position_before"])
        else:
            assert path == "/channel-turn"
            sig.verify_channel(key, advice, sig.policy_context(*args, digest))
            kind = {"panel_channel": "开关面板", "relay_channel": "双路继电器"}[advice["device_kind"]]
            label, channel = kind + str(advice["device_index"]), advice["channel"]
            rows[label]["state"]["channel_power"][str(channel)] = False
            receipt.update(status="contact_observed", label=label, channel=channel, requested_closed=False,
                           contact_before=True, contact_after=False, other_contacts_unchanged=True)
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
            self.end_headers()
            self.wfile.write(encoded)

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    binding = tmp_path / "binding.json"
    monkeypatch.setenv("MOSSWORK_LAMP_BINDING", str(binding))
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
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
    room.no_ack = case in ("missing_ack", "motor_ack_lost")
    room.drift = case == "unrelated_drift"
    first = room.submit()
    report = first.response_metadata["office_scene"]
    assert report["complete"] is complete and report["verified_writes"] == verified
    assert report["targets"] == 15 and len(room.writes) == expected
    if complete:
        assert report["at_goal"] == 15 and report["other_properties_unchanged"]
    if case == "unrelated_drift":
        assert report["at_goal"] == 15 and not report["other_properties_unchanged"]
    if case in ("only_motor", "motor_ack_lost"):
        assert room.writes == ["/room-curtain-turn"]
    if room.no_ack:
        assert report["status"] == "requires_review" and report["at_goal"] == (15 if case == "motor_ack_lost" else 4)
    assert [p for p, _ in room.frames] == ["residential.room.with_scenes.v1"] + (
        [] if case == "all_satisfied" else ["residential.scene.steps.v1"])
    assert len(room.questions) == 1
    assert room.submit().response_metadata["office_scene"] == report
    assert len(room.writes) == expected and len(room.questions) == 1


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


WALL_LIGHTS_AND_CURTAIN = {
    "text": "把第一道帘子合上，同时点亮这两盏壁灯。",
    "steps": [{"targets": "room_lamps", "labels": ["device-1", "device-3"], "goal": True},
              {"targets": "room_curtains", "labels": ["device-5"], "goal": 0}],
}


@pytest.mark.parametrize("employee_room", [WALL_LIGHTS_AND_CURTAIN], indirect=True)
def test_employee_reviews_exact_lamps_and_curtain_then_executes_once(employee_room):
    room = employee_room
    report = room.submit().response_metadata["office_scene"]
    assert report["complete"] and report["targets"] == report["at_goal"] == report["verified_writes"] == 3, (report, room.writes)
    assert report["other_properties_unchanged"]
    question, = room.questions
    assert all(name in question["question"] for name in ["壁灯1", "壁灯2", "device-5", "0%"])
    assert all(name not in question["question"] for name in ["阅读灯", "吊灯"])
    assert room.submit().response_metadata["office_scene"] == report
    assert len(room.questions) == 1 and len(room.writes) == 3


@pytest.mark.parametrize("employee_room", [{"text": "壁灯现在什么状态？", "initial_action": "read", "steps": []}], indirect=True)
def test_planning_enrollment_preserves_regular_read(employee_room):
    reply = employee_room.submit()
    assert reply.content and not employee_room.writes and not employee_room.questions
    assert [protocol for protocol, _ in employee_room.frames] == ["residential.room.with_scenes.v1"]


@pytest.mark.parametrize("employee_room", [{
    "text": "打开两盏壁灯，关闭阅读灯，同时把窗帘开到一半。",
    "steps": [
        {"targets": "room_lamps", "labels": ["device-2"], "goal": False},
        {"targets": "room_lamps", "labels": ["device-1", "device-3"], "goal": True},
        {"targets": "room_curtains", "labels": ["device-5"], "goal": 50},
    ],
}], indirect=True)
def test_employee_confirms_opposite_lamp_goals_and_curtain(employee_room):
    room = employee_room
    room.rows["device-2"]["state"]["power"] = True
    report = room.submit().response_metadata["office_scene"]
    assert report["complete"] and report["other_properties_unchanged"]
    assert report["at_goal"] == report["targets"] == report["verified_writes"] == 4
    assert [room.rows[f"device-{i}"]["state"]["power"] for i in range(1, 5)] == [True, False, True, False]
    assert room.rows["device-5"]["state"]["position_percent"] == 50
    question, = room.questions
    assert all(term in question["question"] for term in ("关闭 1 盏灯（阅读灯）", "打开 2 盏灯（壁灯1、壁灯2）", "50%"))
    assert room.submit().response_metadata["office_scene"] == report
    assert len(room.writes) == 4 and len(room.questions) == 1


@pytest.mark.parametrize("employee_room", [{
    "text": "先开阅读灯再关阅读灯。",
    "steps": [
        {"targets": "room_lamps", "labels": ["device-2"], "goal": True},
        {"targets": "room_lamps", "labels": ["device-2"], "goal": False},
    ],
}], indirect=True)
def test_employee_requires_an_ordered_contract_to_change_same_lamp_twice(employee_room):
    room = employee_room
    reply = room.submit()
    assert "office_scene" not in reply.response_metadata
    assert not room.questions and not room.writes
