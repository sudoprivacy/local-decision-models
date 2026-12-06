import copy
import hashlib
import importlib
import json
import sys
import threading
import time
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm.home_mock import MockGateway

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "scripts", ROOT / "plugins", ROOT / "plugins/office-lamp"):
    sys.path.insert(0, str(folder))

import lamp_score_receipt as scores
import site_lamp_status
import site_lamp_turn
import site_property_turn
from home_room_selection import select_room_action


@pytest.mark.parametrize("text", [
    "明天把阅读灯亮度调到40%", "把阅读灯亮度调到0%", "把阅读灯亮度调到101%",
    "把阅读灯色温调到4000%", "把阅读灯亮度调到40K", "把阅读灯色温调到2000K",
    "打开开关面板1的背光，并闭合第1路", "请打开双路继电器1第1路",
])
def test_property_command_never_accepts_another_unit_action_or_schedule(text):
    command = scores.property_command(text)
    assert command is None or command[0] != "阅读灯"


def test_backlight_scoring_distinguishes_contact_and_unknown_state():
    choices = []
    def choose(data, question, options):
        choices.append(options)
        return ("开关面板1" if "开关面板1" in options else "clarify"), 1

    state = {"channel_power": {"1": True}, "backlight_on": False}
    row = {"label": "开关面板1", "product_type": 13, "online": True, "state": state}
    room = {"observed_at": "2026-01-01T01:00:00+00:00", "devices": [row]}
    for initial in (False, True, None):
        state["backlight_on"] = initial
        choices.clear()
        select_room_action("请关闭开关面板1的背光", room, choose)
        assert len(choices) == 3  # Room scope, selected device, then action.
        actions = choices[-1]
        assert "close_contact" not in actions and "open_contact" not in actions
        assert ("backlight_off" in actions) is (initial is not None)
    state["backlight_on"] = 1
    with pytest.raises(ValueError):
        select_room_action("查看面板背光", room, choose)


def test_employee_property_handler_change_restore_and_replay(tmp_path, monkeypatch):
    web = pytest.importorskip("office-lamp.main", exc_type=ImportError)
    expiry = time.time() + 3600
    base = {"actor": "fixture-employee", "thread": "fixture-room", "expires_at": expiry}
    config = {**base, "environment": "fixture", "ledger": str(tmp_path / "ledger.sqlite")}
    rows = [
        dict(label="灯1", name="阅读灯", room_id=201, node_id=101, product_type=3,
             property="brightness_percent", values=[40, 50]),
        dict(label="灯1", name="阅读灯", room_id=201, node_id=101, product_type=3,
             property="color_temperature_kelvin", values=[4000, 4200]),
        dict(label="开关面板1", name="开关面板1", room_id=201, node_id=102, product_type=13,
             property="backlight_on", values=[False, True], node_channels=[1]),
        dict(label="双路继电器1", name="双路继电器1", room_id=201, node_id=103, product_type=7,
             property="backlight_on", values=[False, True], node_channels=[1, 2]),
    ]
    for row in rows:
        row.update(physical_target_confirmed=True, manual_control="app")
    policy = {**base, "gateway_identity": "synthetic", "properties": rows}
    for field, prefix in (("web_key", "web_key"), ("web_score_key", "property_web_score_key")):
        path = tmp_path / (prefix + ".key")
        path.write_bytes((prefix.encode() + b"test") * 6)
        config[prefix + "_file"] = str(path)
        policy[field + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    approved = tmp_path / "LocalDecisionModels/properties/policy.private.json"
    approved.parent.mkdir(parents=True)
    approved.write_text(json.dumps(policy))
    config["property_policy_sha256"] = hashlib.sha256(approved.read_bytes()).hexdigest()
    profile = tmp_path / "turn.json"
    profile.write_text(json.dumps(config))
    registered = [{k: r[k] for k in ("label", "node_id", "room_id", "product_type")} for r in rows]
    status = {**base, **registered[0], "gateway_identity": "synthetic",
              "read_nodes": [registered[i] for i in (0, 2, 3)]}
    dispatches = []
    with ExitStack() as stack:
        mock = stack.enter_context(MockGateway())
        mock.nodes = [
            dict(id=101, n="阅读灯", pt=3, params={"p": True, "l": 40, "ct": 4000}),
            dict(id=102, n="面板", pt=13, params={"1-sp": False, "0-blp": False}),
            dict(id=103, n="继电器", pt=7, params={"1-p": True, "2-p": False, "0-blp": False}),
        ]
        for node in mock.nodes:
            node.update(nt=2, roomid=201, o=True)
        original = copy.deepcopy(mock.nodes)
        normal = mock.respond

        def respond(frame):
            if frame["method"] != "gateway_set.prop":
                return normal(frame)
            (target,) = frame["nodes"]
            (node,) = [n for n in mock.nodes if n["id"] == target["id"]]
            assert len(target["set"]) == 1 and target["nt"] == 2
            dispatches.append(target)
            node["params"].update(target["set"])
            return {"id": frame["id"], "result": "ok"}

        monkeypatch.setattr(mock, "respond", respond)
        monkeypatch.setattr(site_lamp_status, "registered_gateway_reader", lambda cfg: mock.reader())
        read_key, write_key = b"test-status", Path(config["web_key_file"]).read_bytes()
        readers = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), site_lamp_status.Handler))
        readers.config, readers.auth = status, b"Bearer " + read_key
        turns = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), site_lamp_turn.Handler))
        turns.config_path, turns.enrollment = profile, config
        turns.stop_directory, turns.environment, turns.auth = None, "fixture", b"Bearer " + write_key
        for srv in (readers, turns):
            worker = threading.Thread(target=srv.serve_forever, daemon=True)
            worker.start()
            stack.callback(worker.join)
            stack.callback(srv.shutdown)
        binding = {**base, "room_advice": True, "property_control": True, "host": "127.0.0.1",
                   "port": turns.server_port, "service_key": write_key.decode(),
                   "property_web_score_key_file": config["property_web_score_key_file"],
                   "property_policy_sha256": config["property_policy_sha256"],
                   "status": {"host": "127.0.0.1", "port": readers.server_port, "service_key": read_key.decode()}}
        monkeypatch.setattr(web, "registered_model", lambda req, policy: True)
        frames = []
        def post(text, target, action, ident):
            def invoke(messages, *, config):
                assert config["tags"] == ["nostream"]
                room = json.loads(messages[0].content.split("\n", 1)[1])
                assert len(room["devices"]) == 3 and messages[1].content == text
                return SimpleNamespace(text=json.dumps(dict(model="home-decision-9b", mode="advice",
                    executed=False, observed_at=room["observed_at"], inference_ms=1, target=target, action=action)))
            req = SimpleNamespace(model=SimpleNamespace(invoke=invoke))
            return web.route_room(req, binding, text, ident, []).result[0].content
        # Replay the very same HTTP body through the field handler after both site reads change.
        from http.client import HTTPConnection
        original_request = HTTPConnection.request
        def capture(conn, method, url, body=None, headers=None, **kwargs):
            if url == "/property-turn":
                frames.append(body)
            return original_request(conn, method, url, body, headers or {}, **kwargs)
        monkeypatch.setattr(HTTPConnection, "request", capture)
        cases = [("灯1", "把阅读灯亮度调到50%", "brighten", "把阅读灯亮度调到40%", "dim"),
                 ("灯1", "把阅读灯色温调到4200K", "cooler", "把阅读灯色温调到4000K", "warmer"),
                 ("开关面板1", "打开办公室开关面板1的背光", "backlight_on", "关闭开关面板1的背光", "backlight_off"),
                 ("双路继电器1", "打开办公室双路继电器1的背光", "backlight_on", "关闭双路继电器1的背光", "backlight_off")]
        for i, (label, change, action, undo, reverse) in enumerate(cases):
            answer = post(change, label, action, f"apply-{i}")
            receipt = json.loads(answer.split("\n\n")[1])
            assert receipt["status"] == "property_observed" and receipt["executed"] and receipt["gateway_ack"]
            assert receipt["other_properties_unchanged"]
            cached = site_property_turn.property_turn(config, json.loads(frames[-1]), lambda: True)
            assert cached == receipt and len(dispatches) == i * 2 + 1
            assert json.loads(post(undo, label, reverse, f"restore-{i}").split("\n\n")[1])["executed"]
            assert mock.nodes == original
        assert len(dispatches) == 8
        assert "有效登记" in post("把阅读灯亮度调到60%", "灯1", "brighten", "unregistered")
        assert "未能同时核实" in post("把阅读灯亮度调到50%", "灯1", "dim", "wrong-score")
        assert "不匹配" in post("打开开关面板1的背光", "双路继电器1", "backlight_on", "wrong-target")
        assert len(dispatches) == 8 and mock.nodes == original
