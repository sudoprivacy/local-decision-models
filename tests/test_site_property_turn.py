import copy
import hashlib
import importlib
import json
import sqlite3
import sys
import threading
import time
from contextlib import ExitStack, closing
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
from home_room_selection import lamp_setting, select_room_action


@pytest.mark.parametrize("text, kelvin", [
    ("把阅读灯的色温调到3800K", 3800),
    ("请把阅读灯的色温调整为 2700 K", 2700),
    ("将阅读灯色温调成6500开尔文", 6500),
    ("把阅读灯的色温调至 4100k", 4100),
    ("阅读灯色温调整到 4000 K 吗？", None),
    ("阅读灯色温调整到 2699 K", None),
    ("阅读灯色温调整到 6501 K", None),
    ("阅读灯色温调整到 4000", None),
    ("阅读灯色温调整到 4000%", None),
    ("把阅读灯的色温调暖一点", None),
    ("打开办公室阅读灯 色温调到2700K", 2700),
    ("请打开阅读灯，并将色温调至6500K", 6500),
])
def test_kelvin_request_agrees_across_model_and_field(text, kelvin):
    expected = None if kelvin is None else ("阅读灯", "color_temperature_kelvin", kelvin)
    assert lamp_setting(text) == scores.property_command(text) == expected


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


@pytest.fixture
def employee_room(tmp_path, monkeypatch):
    web = pytest.importorskip("office-lamp.main", exc_type=ImportError)
    from office_lamp_fixture import LampFixture
    expiry = time.time() + 3600
    base = {"actor": "fixture-employee", "thread": "fixture-room", "expires_at": expiry}
    config = {**base, "environment": "fixture", "ledger": str(tmp_path / "ledger.sqlite")}
    rows = [
        dict(label="灯1", name="阅读灯", room_id=201, node_id=101, product_type=3,
             property="brightness_percent", values=[40, 50]),
        dict(label="灯1", name="阅读灯", room_id=201, node_id=101, product_type=3,
             property="color_temperature_kelvin", values=[2700, 4000, 4200]),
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
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    approved = tmp_path / "LocalDecisionModels/properties/policy.private.json"
    approved.parent.mkdir(parents=True)
    approved.write_text(json.dumps(policy))
    config["property_policy_sha256"] = hashlib.sha256(approved.read_bytes()).hexdigest()
    profile = tmp_path / "turn.json"
    registered = [{k: r[k] for k in ("label", "node_id", "room_id", "product_type")} for r in rows]
    status = {**base, **registered[0], "gateway_identity": "synthetic",
              "read_nodes": [registered[i] for i in (0, 2, 3)]}
    power_key = tmp_path / "named-power.key"
    power_key.write_bytes(b"distinct-test-named-lamp-score-key.")
    config.update(grant="fixture-power", grant_mode="repeatable", target=status,
                  web_score_key_file=str(power_key))
    profile.write_text(json.dumps(config))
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
        turns.call_device = LampFixture(mock)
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
        model_calls = []
        def post(text, target, action, ident, history=(), *, typed=False, **model_fields):
            def invoke(messages, *, config):
                assert config["tags"] == ["nostream"]
                schema = messages[0].content.split("\n", 1)[0]
                model_calls.append((schema, messages[1].content))
                if schema == "residential.room.observation.v6" and not typed and "same_lamp_open" not in model_fields:
                    from httpx import Request, Response
                    from openai import BadRequestError
                    detail = "unsupported residential observation schema"
                    response = Response(400, request=Request("POST", "http://127.0.0.1/v1/chat/completions"))
                    raise BadRequestError(detail, response=response, body={"message": detail})
                room = json.loads(messages[0].content.split("\n", 1)[1])
                if "devices" not in room:
                    assert messages[1].content == text
                    opening = text.startswith("打开办公室阅读灯") or model_fields.get("same_lamp_open") is True
                    assert opening or text == "关闭办公室阅读灯"
                    return SimpleNamespace(text=json.dumps(dict(model="home-decision-9b", mode="advice",
                        executed=False, inference_ms=1, lamp_name=room["lamp_name"], power_before=room["power"],
                        model_action="turn_on" if opening else "turn_off")))
                assert len(room["devices"]) == len(status["read_nodes"]) and messages[1].content == text
                if "room_backlight" in model_fields or "room_brightness" in model_fields:
                    assert schema in {"residential.room.observation.v5", "residential.room.lamp_goals.v1"}
                    assert room["brightness_request"] == {"step_pp": 10, "amounts": scores.brightness_mentions(text)}
                    assert room["completed_power_changes"] == [] and room["latest_change"] is None
                return SimpleNamespace(text=json.dumps(dict(model="home-decision-9b", mode="advice",
                    executed=False, observed_at=room["observed_at"], inference_ms=1, target=target, action=action,
                    **model_fields)))
            req = SimpleNamespace(model=SimpleNamespace(invoke=invoke))
            return web.route_room(req, binding, text, ident, history).result[0].content
        # Replay the very same HTTP body through the field handler after both site reads change.
        from http.client import HTTPConnection
        original_request = HTTPConnection.request
        def capture(conn, method, url, body=None, headers=None, **kwargs):
            if url == "/property-turn":
                frames.append(body)
            return original_request(conn, method, url, body, headers or {}, **kwargs)
        monkeypatch.setattr(HTTPConnection, "request", capture)
        yield SimpleNamespace(post=post, binding=binding, mock=mock, dispatches=dispatches, frames=frames, model_calls=model_calls,
                              config=config, original=original, web=web, turns=turns)


@pytest.mark.parametrize("full_lamp_frame", [False, True])
def test_registered_model_frame_never_takes_a_missing_property_from_employee_text(employee_room, monkeypatch, full_lamp_frame):
    site = employee_room
    site.binding["room_property_receipts"] = True
    if full_lamp_frame:
        site.binding["lamp_kelvin_choices"] = {"灯1": [2700, 4000, 4200]}
    parser = importlib.import_module("office-lamp.lamp_score_receipt")
    monkeypatch.setattr(parser, "property_command", lambda text: pytest.fail("Local phrase parser was called"))
    monkeypatch.setattr(parser, "open_kelvin_command", lambda text: pytest.fail("Local compound parser was called"))
    for idx, (raw, label, action) in enumerate([
        ("把阅读灯亮度调到50%", "灯1", "brighten"),
        ("打开办公室开关面板1的背光", "开关面板1", "backlight_on"),
        ("打开办公室双路继电器1的背光", "双路继电器1", "backlight_on"),
        ("把阅读灯色温调到4200K", "灯1", "cooler"),
        ("打开办公室阅读灯 色温调到2700K", "灯1", "warmer"),
    ]):
        reply = site.post(raw, label, action, f"missing-{idx}")
        expected_schema = "residential.room.lamp_goals.v1" if full_lamp_frame else "residential.room.observation.v5"
        assert site.model_calls[-1] == (expected_schema, raw)
        assert "未改变设备" in reply and not site.dispatches and not site.frames
        calls = list(site.model_calls)
        assert "已处理" in site.post(raw, label, action, f"missing-{idx}")
        assert site.model_calls == calls and not site.dispatches
    raw = "请让阅读灯亮度最后达到50%"
    reply = site.post(raw, "灯1", "brighten", "explicit", room_brightness=dict(
        before=40, goal=50, mode="set", amount=50, literal="50%"))
    assert json.loads(reply.split("\n\n")[1])["gateway_ack"] is True
    assert [frame["set"] for frame in site.dispatches] == [{"l": 50}]


def test_property_write_holds_if_second_gateway_verification_fails(employee_room):
    room = employee_room
    checked = []

    def connect(binding):
        checked.append(binding["node_id"])
        if len(checked) == 2:
            raise ValueError("gateway identity changed")
        return site_lamp_status.registered_reader(binding, room.mock.reader())

    room.turns.connect_node = connect
    answer = room.post("把阅读灯亮度调到50%", "灯1", "brighten", "changed-network")
    assert "verification_failed" in answer
    assert checked == [101, 101] and not room.dispatches


@pytest.mark.parametrize("label", ["开关面板1", "双路继电器1"])
def test_model_selected_indicator_uses_raw_message_and_only_writes_the_indicator(employee_room, label):
    site = employee_room
    assert site.binding["property_control"] and not site.binding.get("room_lamp_control")
    for index, (raw, action, before, goal) in enumerate([
        (f"  让{label}自己的定位小灯亮一下。 ", "backlight_on", False, True),
        (f"{label}上面那颗指示灯帮我熄掉", "backlight_off", True, False),
    ]):
        reply = site.post(raw, label, action, f"indicator-{index}", room_backlight={"before": before, "goal": goal})
        recorded = json.loads(reply.split("\n\n")[1])
        assert recorded["executed"] and recorded["gateway_ack"] and recorded["other_properties_unchanged"]
        frame = json.loads(site.frames[-1])
        assert frame["text"] == raw and frame["advice"]["room_backlight"] is True
        assert site_property_turn.property_turn(site.config, frame, lambda: True) == recorded
        assert len(site.dispatches) == index + 1
        with pytest.raises(PermissionError):
            site_property_turn.property_turn(site.config, {**frame, "text": raw + "改动"}, lambda: True)
    assert site.mock.nodes == site.original


def test_employee_property_handler_change_restore_and_replay(employee_room):
    post, config, frames = employee_room.post, employee_room.config, employee_room.frames
    mock, original, dispatches = employee_room.mock, employee_room.original, employee_room.dispatches
    binding = employee_room.binding
    cases = [("灯1", "把阅读灯亮度调到50%", "brighten", "把阅读灯亮度调到40%", "dim"),
             ("灯1", "请把阅读灯的色温调整为 4200 K", "cooler", "将阅读灯色温调成4000开尔文", "warmer"),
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
    assert "目标色温" in post("把阅读灯调暖一点", "灯1", "warmer", "missing-kelvin")
    for i, text in enumerate(("怎么把阅读灯的色温调整为 4200 K？", "明天把阅读灯的色温调成4200K",
                              "不要把阅读灯的色温调整到4200K", "把阅读灯和壁灯的色温调成4200K")):
        post(text, "灯1", "cooler", f"not-immediate-one-lamp-{i}")
    binding["property_control"] = False
    assert "尚未启用" in post("请把阅读灯的色温调整为 4200 K", "灯1", "cooler", "no-grant")
    assert len(dispatches) == 8 and mock.nodes == original
    with closing(sqlite3.connect(config["ledger"])) as db:
        timings = db.execute("SELECT dispatch_unix_ms,ack_unix_ms,matched_unix_ms FROM node_write_timing").fetchall()
    assert len(timings) == 8 and all(start <= ack <= matched for start, ack, matched in timings)


@pytest.mark.parametrize("initial_power", [True, False])
def test_combined_kelvin_uses_enrolled_legs_and_restores(employee_room, initial_power):
    room = employee_room
    if not initial_power:
        room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    room.mock.nodes[0]["params"]["p"] = initial_power
    original = copy.deepcopy(room.mock.nodes)
    text = "打开办公室阅读灯 色温调到2700K"
    answer = room.post(text, "灯1", "warmer", "compound")
    assert '"status": "property_observed"' in answer, answer
    transitions = [frame["set"] for frame in room.dispatches]
    assert transitions == ([{"ct": 2700}] if initial_power else [{"p": True}, {"ct": 2700}])
    assert room.mock.nodes[0]["params"] == {"p": True, "ct": 2700, "l": 40}
    assert room.mock.nodes[1:] == original[1:]
    previous_calls = list(room.model_calls)
    replay_notice = "已受理，请核对原回执"
    assert replay_notice in room.post(text, "灯1", "keep", "compound")
    assert room.model_calls == previous_calls
    assert len(room.dispatches) == len(transitions)
    room.post("把阅读灯色温调到4000K", "灯1", "cooler", "restore-ct")
    if not initial_power:
        history = [room.web.AIMessage(content=answer)]
        assert room.web.last_restore_ref(history) == "compound"
        closed = room.post("关闭办公室阅读灯", "灯1", "turn_off", "restore-power", history)
        assert '"status": "restored"' in closed, closed
    assert room.mock.nodes == original
    assert replay_notice in room.post(text, "灯1", "warmer", "compound")
    assert len(room.dispatches) == 2 * len(transitions)


@pytest.mark.parametrize("power", [True, False])
@pytest.mark.parametrize("supports_v6", [True, False])
@pytest.mark.parametrize("literal", ["2700K", "两千七百开尔文"])
def test_typed_kelvin_cannot_add_a_power_leg_from_employee_wording(employee_room, power, supports_v6, literal):
    room = employee_room
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    room.mock.nodes[0]["params"]["p"] = power
    original = copy.deepcopy(room.mock.nodes)
    raw = "打开办公室阅读灯 色温调到" + literal
    answer = room.post(raw, "灯1", "warmer", "typed-kelvin-only", typed=supports_v6,
                       room_kelvin={"before": 4000, "goal": 2700, "literal": literal})
    versions = ["v6"] if supports_v6 else ["v6", "v5"]
    assert room.model_calls == [(f"residential.room.observation.{version}", raw) for version in versions]
    assert room.mock.nodes[0]["params"]["p"] is power
    if power:
        receipt = json.loads(answer.split("\n\n")[1])
        assert receipt["executed"] and receipt["gateway_ack"] and receipt["other_properties_unchanged"]
        assert len(room.frames) == 1 and json.loads(room.frames[0])["text"] == raw
        assert [frame["set"] for frame in room.dispatches] == [{"ct": 2700}]
        restored = room.post("请把阅读灯的色温恢复到4000K", "灯1", "cooler", "typed-kelvin-restore",
                             typed=supports_v6, room_kelvin={"before": 2700, "goal": 4000, "literal": "4000K"})
        assert json.loads(restored.split("\n\n")[1])["gateway_ack"]
        assert [frame["set"] for frame in room.dispatches] == [{"ct": 2700}, {"ct": 4000}]
    else:
        assert "请先打开" in answer and not room.frames and not room.dispatches
    assert room.mock.nodes == original


def configure_compound_power_endpoint(room, tmp_path, *, primary, acknowledge=True):
    """Use the field HTTP handler and a loopback actuator for both lamp roles."""
    from site_field_process import NAMED_LAMP_RELEASE
    from ldm.yeelight import exchange

    cfg = room.config
    status = cfg["target"]
    handle = "a" * 64
    alternate = dict(label="灯2", node_id=104, room_id=201, product_type=3)
    reading = dict(label="灯1", node_id=101, room_id=201, product_type=3)
    other = dict(room.original[0], id=104, n="另一盏灯", params=dict(room.original[0]["params"]))
    room.mock.nodes.append(other)
    status.update(reading if primary else alternate)
    extra = alternate if primary else reading
    status["additional_lamps"] = {str(extra["node_id"]): handle}
    status["read_nodes"].append(alternate)
    cfg.update(additional_lamps={handle: extra}, lamp_cli=["fixture", NAMED_LAMP_RELEASE])
    room.turns.config_path.write_text(json.dumps(cfg))
    directory = tmp_path / "LocalDecisionModels/OfficeGateway"
    directory.mkdir(exist_ok=True)
    key = tmp_path / "read.key"
    key.write_text(room.binding["status"]["service_key"])
    (directory / "status.json").write_text(json.dumps(dict(
        status, port=room.binding["status"]["port"], status_key_file=str(key))))
    room.binding.update(room_lamp_control=primary, room_named_lamp_control=not primary,
                        web_score_key_file=cfg["web_score_key_file"])

    legacy_device = room.turns.call_device

    def set_power(local, operation, *args):
        if operation != "set-power":
            return legacy_device(local, operation, *args)
        before, goal, request_key, scope = args
        assert (before, goal) in (("off", "on"), ("on", "off"))
        assert local["target"]["node_id"] == 101 and request_key and scope
        assert room.mock.reader().query("gateway_get.node", 101)[0]["params"]["p"] is (before == "on")
        result = exchange(*room.mock.address, {"id": 1, "method": "gateway_set.prop",
                          "nodes": [{"id": 101, "nt": 2, "set": {"p": goal == "on"}}]})
        assert result["result"] == "ok"
        assert room.mock.reader().query("gateway_get.node", 101)[0]["params"]["p"] is (goal == "on")
        return dict(status="applied", requested_power=goal, restore_power=before,
                    write_attempts_upper_bound=1, last_write_acknowledged=acknowledge)

    room.turns.call_device = set_power


@pytest.mark.parametrize(("primary", "acknowledge"), [(True, True), (False, True), (True, False)])
def test_compound_uses_original_words_for_absolute_power_and_kelvin(employee_room, tmp_path, monkeypatch, primary, acknowledge):
    from http.client import HTTPConnection

    room = employee_room
    configure_compound_power_endpoint(room, tmp_path, primary=primary, acknowledge=acknowledge)
    room.mock.nodes[0]["params"]["p"] = False
    others = copy.deepcopy(room.mock.nodes[1:])
    posts = []
    original_request = HTTPConnection.request
    def record(conn, method, url, body=None, headers=None, **kwargs):
        if url in ("/absolute-lamp-turn", "/property-turn", "/scored-lamp-turn", "/named-lamp-turn"):
            posts.append((url, json.loads(body)))
        return original_request(conn, method, url, body, headers or {}, **kwargs)
    monkeypatch.setattr(HTTPConnection, "request", record)
    raw = "劳驾把阅读灯点亮，色温就用2700K。"
    ident = "compound-absolute"
    fields = dict(same_lamp_open=True,
                  room_power_confirmation={"before": False, "action": "turn_on", "target": "灯1"},
                  room_kelvin={"before": 4000, "goal": 2700, "literal": "2700K"})
    answer = room.post(raw, "灯1", "warmer", ident, **fields)
    assert [url for url, _ in posts] == (["/absolute-lamp-turn", "/property-turn"] if acknowledge else ["/absolute-lamp-turn"]), answer
    assert all(body["text"] == raw and body["message"] == ident for _, body in posts)
    assert ("target_handle" in posts[0][1]) == (not primary)
    assert not acknowledge or "property_observed" in answer
    assert acknowledge or "尚未提交" in answer
    assert room.mock.nodes[0]["params"] == {"p": True, "l": 40, "ct": 2700 if acknowledge else 4000}
    assert room.mock.nodes[1:] == others
    before_replay = list(room.dispatches)
    room.post(raw, "灯1", "warmer", ident, **fields)
    assert room.dispatches == before_replay
    if acknowledge:
        restored_kelvin = room.post("请把阅读灯的色温恢复到4000K", "灯1", "cooler", "restore-ct", typed=True,
                                    room_kelvin={"before": 2700, "goal": 4000, "literal": "4000K"})
        assert "property_observed" in restored_kelvin
        restore_power = room.post("请关掉阅读灯", "灯1", "turn_off", "restore-power", typed=True)
        assert "power_observed" in restore_power
        assert [frame["set"] for frame in room.dispatches] == [{"p": True}, {"ct": 2700}, {"ct": 4000}, {"p": False}]
        assert room.mock.nodes[0]["params"] == {"p": False, "l": 40, "ct": 4000}
        assert room.mock.nodes[1:] == others


@pytest.mark.parametrize("named_enabled", [False, True])
def test_compound_primary_uses_registered_role_under_ordinary_display_name(employee_room, named_enabled, monkeypatch):
    room = employee_room
    room.mock.nodes[0]["params"]["p"] = False
    room.binding.update(room_lamp_control=True, room_named_lamp_control=named_enabled,
                        web_score_key_file=room.config["web_score_key_file"])
    raw = "先点亮阅读灯，再把它调到2700K。"
    from http.client import HTTPConnection
    original_request = HTTPConnection.request
    endpoints = []
    def capture(conn, method, url, body=None, headers=None, **kwargs):
        if url in ("/scored-lamp-turn", "/named-lamp-turn", "/property-turn"):
            endpoints.append(url)
        return original_request(conn, method, url, body, headers or {}, **kwargs)
    monkeypatch.setattr(HTTPConnection, "request", capture)
    reply = room.post(raw, "灯1", "warmer", "two-steps", same_lamp_open=True,
                      room_power_confirmation={"before": False, "action": "turn_on", "target": "灯1"},
                      room_kelvin={"before": 4000, "goal": 2700, "literal": "2700K"})
    assert endpoints == ["/scored-lamp-turn", "/property-turn"], reply
    assert room.model_calls == [("residential.room.observation.v6", raw)]
    assert [frame["set"] for frame in room.dispatches] == [{"p": True}, {"ct": 2700}]
    assert room.mock.nodes[0]["params"] == {"p": True, "l": 40, "ct": 2700}
    assert room.mock.nodes[1:] == room.original[1:]
    assert "恢复办公室演示灯" in reply


def test_typed_compound_binds_both_legs_and_replay(employee_room):
    room = employee_room
    room.mock.nodes[0]["params"]["p"] = False
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    raw = "先点亮阅读灯，再让它亮在２７００开尔文。"
    fields = dict(same_lamp_open=True, room_kelvin={"before": 4000, "goal": 2700, "literal": "２７００开尔文"},
                  room_power_confirmation={"before": False, "action": "turn_on", "target": "灯1"})
    answer = room.post(raw, "灯1", "warmer", "two-actions", **fields)
    assert '"status": "property_observed"' in answer, answer
    assert room.model_calls == [("residential.room.observation.v6", raw)]
    assert [frame["set"] for frame in room.dispatches] == [{"p": True}, {"ct": 2700}]
    recorded = json.loads(room.frames[-1])
    assert recorded["text"] == raw and recorded["advice"]["same_lamp_open"] is True
    assert site_property_turn.property_turn(room.config, recorded, lambda: True)["gateway_ack"] is True
    for changed in (dict(recorded, text=raw+"？"), dict(recorded, advice={k: v for k, v in recorded["advice"].items() if k != "same_lamp_open"})):
        with pytest.raises(PermissionError):
            site_property_turn.property_turn(room.config, changed, lambda: True)
    assert len(room.dispatches) == 2


@pytest.mark.parametrize("changed_read", [{"power": True}, {"bound": False}, {"online": False}])
def test_compound_stops_both_writes_when_named_lamp_changes(employee_room, monkeypatch, changed_read):
    room = employee_room
    room.mock.nodes[0]["params"]["p"] = False
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    read = room.web.read_status
    def changed_status(policy, **kwargs):
        current = read(policy, **kwargs)
        if kwargs.get("named_lamp"):
            return {**current, **changed_read}
        return current
    monkeypatch.setattr(room.web, "read_status", changed_status)
    raw = "阅读灯用2700K，顺便点亮它。"
    reply = room.post(raw, "灯1", "warmer", "changed", same_lamp_open=True,
                      room_power_confirmation={"before": False, "action": "turn_on", "target": "灯1"},
                      room_kelvin={"before": 4000, "goal": 2700, "literal": "2700K"})
    assert "尚未提交" in reply and not room.dispatches
    assert room.model_calls == [("residential.room.observation.v6", raw)]


@pytest.mark.parametrize("proof", [None, {"before": False, "action": "turn_on", "target": "灯2"}])
def test_open_requires_a_matching_power_score_even_with_typed_compound(employee_room, monkeypatch, proof):
    room = employee_room
    room.mock.nodes[0]["params"]["p"] = False
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    from unittest.mock import Mock
    separate = Mock(return_value="单灯模型没有确认开灯")
    monkeypatch.setattr(room.web, "web_lamp_score", separate)
    fields = dict(same_lamp_open=True, room_kelvin={"before": 4000, "goal": 2700, "literal": "2700K"})
    if proof is not None:
        fields["room_power_confirmation"] = proof
    raw = "只把阅读灯色温设成2700K。"
    room.post(raw, "灯1", "warmer", "crosscheck", **fields)
    assert separate.call_count == int(proof is None)
    if proof is None:
        assert separate.call_args.kwargs["employee_text"] == raw
    assert not room.dispatches


def test_typed_response_without_kelvin_value_does_not_extract_one_from_employee_text(employee_room):
    room = employee_room
    raw = "把阅读灯的色温调到2700K"
    room.post(raw, "灯1", "warmer", "missing-goal", typed=True)
    assert room.model_calls == [("residential.room.observation.v6", raw)]
    assert not room.frames and not room.dispatches


def test_no_open_when_kelvin_missing_or_not_authorized(employee_room):
    room = employee_room
    room.mock.nodes[0]["params"]["p"] = False
    text = "打开办公室阅读灯 色温调到2700K"
    assert "开灯权限" in room.post(text, "灯1", "warmer", "no-power")
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    assert "有效登记" in room.post(text.replace("2700", "2900"), "灯1", "warmer", "no-kelvin")
    assert "同时核实" in room.post(text, "灯1", "turn_on", "power-score-only")
    assert "不匹配" in room.post(text, "开关面板1", "warmer", "other-target")
    assert "2700–6500" in room.post(text.replace("2700", "2200"), "灯1", "turn_on", "out-of-range")
    assert not room.dispatches


@pytest.mark.parametrize("setting_delivered", [True, False])
def test_power_succeeded_but_kelvin_unconfirmed_keeps_recovery_receipt(employee_room, monkeypatch, setting_delivered):
    room = employee_room
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    room.mock.nodes[0]["params"]["p"] = False
    text = "打开办公室阅读灯 色温调到2700K"
    actual = room.web.http.client.HTTPConnection.request

    def disconnect(conn, method, path, *args, **kwargs):
        if path == "/property-turn":
            if setting_delivered:
                actual(conn, method, path, *args, **kwargs)
                assert conn.getresponse().status == 200
            raise OSError("fixture transport unavailable")
        return actual(conn, method, path, *args, **kwargs)

    monkeypatch.setattr(room.web.http.client.HTTPConnection, "request", disconnect)
    answer = room.post(text, "灯1", "warmer", "partial")
    assert "网关已读回开启" in answer and "尚无可核对的属性回执" in answer
    observed_ct = 2700 if setting_delivered else 4000
    assert room.mock.nodes[0]["params"] == {"p": True, "l": 40, "ct": observed_ct}
    assert "已受理，请核对原回执" in room.post(text, "灯1", "keep" if setting_delivered else "warmer", "partial")
    monkeypatch.setattr(room.web.http.client.HTTPConnection, "request", actual)
    if setting_delivered:
        restored_ct = room.post("把阅读灯色温调到4000K", "灯1", "cooler", "recover-temperature")
        assert '"status": "property_observed"' in restored_ct
    history = [room.web.AIMessage(content=answer)]
    closed = room.post("关闭办公室阅读灯", "灯1", "turn_off", "recover-partial", history)
    assert '"status": "restored"' in closed, closed
    expected_ct = [{"ct": 2700}, {"ct": 4000}] if setting_delivered else []
    assert [r["set"] for r in room.dispatches] == [{"p": True}, *expected_ct, {"p": False}]
    assert room.mock.nodes[0]["params"] == {"p": False, "l": 40, "ct": 4000}


@pytest.mark.parametrize("power", [False, True])
@pytest.mark.parametrize("supports_v6", [False, True])
def test_plain_model_keep_cannot_become_a_kelvin_or_power_write(employee_room, power, supports_v6):
    room = employee_room
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    room.mock.nodes[0]["params"]["p"] = power
    before = copy.deepcopy(room.mock.nodes)
    raw = "打开办公室阅读灯 色温调到4000K"
    answer = room.post(raw, "灯1", "keep", "keep-current-room", typed=supports_v6)
    assert "保持现状" in answer and ("当前开启" if power else "当前关闭") in answer
    assert room.mock.nodes == before and not room.dispatches and not room.frames
    assert all(original == raw for _, original in room.model_calls)
    assert len(room.model_calls) == (1 if supports_v6 else 2)


def test_open_at_requested_kelvin_writes_only_power(employee_room):
    room = employee_room
    room.binding.update(room_named_lamp_control=True, web_score_key_file=room.config["web_score_key_file"])
    room.mock.nodes[0]["params"]["p"] = False
    raw = "打开办公室阅读灯 色温调到4000K"
    answer = room.post(raw, "灯1", "keep", "only-power", same_lamp_open=True,
                       room_kelvin={"before": 4000, "goal": 4000, "literal": "4000K"},
                       room_power_confirmation={"target": "灯1", "before": False, "action": "turn_on"})
    assert '"status": "already_at_state"' in answer
    assert [frame["set"] for frame in room.dispatches] == [{"p": True}]


def test_employee_kelvin_revision_changes_only_reviewed_values(employee_room, tmp_path):
    import amend_office_kelvin as amend

    room = employee_room
    base = tmp_path / "LocalDecisionModels/properties/policy.private.json"
    original_bytes = base.read_bytes()
    old = json.loads(original_bytes)
    earlier = room.config["property_policy_sha256"]
    set_temp = "把阅读灯色温调到4500K"
    assert "有效登记" in room.post(set_temp, "灯1", "cooler", "before-amendment")
    assert not room.dispatches
    scope = {k: v for k, v in old.items() if k != "properties"}
    row = old["properties"][1]
    target = {k: v for k, v in row.items() if k not in {"values", "manual_control", "physical_target_confirmed"}}
    target["baseline"] = 4000
    state = dict(p=True, ct=4000, l=40)
    start = dict(power=True, baseline_ct=4000, baseline_brightness=40)
    approved = amend.proposal(old, room.config, scope, target, start, state, [4000, 4500])
    raw = json.dumps(dict(base_sha256=earlier, policy=approved)).encode()
    revision = amend.digest(raw)
    site_property_turn.revision_path(base, revision).write_bytes(raw)
    room.config.update(property_policy_sha256=revision, property_base_sha256=earlier)
    room.turns.config_path.write_text(json.dumps(room.config))
    room.binding["property_policy_sha256"] = revision
    for i, (text, direction, expected) in enumerate([
        (set_temp, "cooler", 4500), ("把阅读灯色温调到4000K", "warmer", 4000)
    ]):
        reply = room.post(text, "灯1", direction, f"revised-{i}")
        receipt = json.loads(reply.split("\n\n")[1])
        assert receipt["gateway_ack"] and receipt["executed"] and room.mock.nodes[0]["params"]["ct"] == expected
    assert "有效登记" in room.post("把阅读灯色温调到5000K", "灯1", "cooler", "outside")
    assert len(room.dispatches) == 2 and room.mock.nodes == room.original and base.read_bytes() == original_bytes


@pytest.mark.parametrize(("raw", "literal", "goal", "accepted"), [
    ("灯调到两千七百 开尔文", "两千七百 开尔文", 2700, True),
    ("当前四千二百零二Ｋ", "四千二百零二Ｋ", 4202, True),
    ("原先三千零一十开尔文现在调整到两千七百K", "两千七百K", 2700, True),
    ("调到两千七百开尔文", "两千七百开尔文", 3700, False),
    ("调到一万四千开尔文", "四千开尔文", 4000, False),
    ("调到三千五开尔文", "三千五开尔文", 3500, False),
    ("调到负四千开尔文", "四千开尔文", 4000, False),
    ("调到1四千开尔文", "四千开尔文", 4000, False),
    ("请调到四千开尔文A", "四千开尔文", 4000, False),
    ("请把壁灯调到３０００Ｋ", "３０００Ｋ", 3000, True),
    ("请把壁灯调到3,000 K", "3,000 K", 3000, True),
    ("请把壁灯调到13000K", "3000K", 3000, False),
    ("请把壁灯调到3000K", "3000K", 3200, False),
    ("请把壁灯调到负3000K", "3000K", 3000, False),
])
def test_grounded_kelvin_receipt_binds_complete_amount_and_turn(tmp_path, raw, literal, goal, accepted):
    key = tmp_path / "score.key"
    key.write_bytes(b"x" * 32)
    context = scores.policy_context("employee", "room", "message", raw, "a" * 64)
    advice = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=30,
                  target="灯2", name="壁灯", property="color_temperature_kelvin", before=4500,
                  goal=goal, kelvin_literal=literal, model_action="warmer")
    signed = scores.sign(key, advice, context, scores.ROOM_KELVIN)
    if accepted:
        assert scores.verify_property(key, signed, context, raw) == signed
    else:
        with pytest.raises(ValueError):
            scores.verify_property(key, signed, context, raw)
    other = scores.policy_context("employee", "room", "another-message", raw, "a" * 64)
    with pytest.raises(ValueError):
        scores.verify_property(key, signed, other, raw)
    with pytest.raises(ValueError):
        scores.verify_property(key, scores.sign(key, advice, context, scores.PROPERTY), context, raw)


def test_brightness_receipt_checks_utterance_arithmetic_and_signature(tmp_path):
    key = tmp_path / "score.key"
    key.write_bytes(b"b" * 32)
    raw = "请把阅读灯再调亮十个点。"
    ctx = scores.policy_context("employee", "room", "m1", raw, "a" * 64)
    advice = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=10,
                  target="灯1", name="阅读灯", property="brightness_percent", before=40, goal=50,
                  brightness_mode="up_by", amount=10, literal="十个点", model_action="brighten")
    signed = scores.sign(key, advice, ctx, scores.ROOM_BRIGHTNESS)
    assert scores.verify_property(key, signed, ctx, raw) == signed
    for change in ({"goal": 51}, {"literal": "五个点"}, {"brightness_mode": "up_default", "literal": None},
                   {"model_action": "dim"}, {"amount": True}):
        with pytest.raises(ValueError):
            scores.verify_property(key, scores.sign(key, {**advice, **change}, ctx, scores.ROOM_BRIGHTNESS), ctx, raw)
    other = scores.policy_context("employee", "room", "m2", raw, "a" * 64)
    with pytest.raises(ValueError):
        scores.verify_property(key, signed, other, raw)
    with pytest.raises(ValueError):
        scores.verify_property(key, scores.sign(key, advice, ctx, scores.PROPERTY), ctx, raw)


def test_relative_brightness_uses_raw_message_and_restores_observed_properties(employee_room):
    site = employee_room
    for i, (raw, action, mode, before, goal, literal) in enumerate([
        ("给阅读灯稍微添点光。", "brighten", "up_default", 40, 50, None),
        ("阅读灯比现在暗十个点。", "dim", "down_by", 50, 40, "十个点"),
    ]):
        model = dict(before=before, goal=goal, mode=mode, amount=10, literal=literal)
        reply = site.post(raw, "灯1", action, f"brightness-{i}", room_brightness=model)
        result = json.loads(reply.split("\n\n")[1])
        assert result["executed"] and result["gateway_ack"] and result["other_properties_unchanged"]
        assert (result["property_before"], result["property_after"]) == (before, goal)
        frame = json.loads(site.frames[-1])
        assert frame["text"] == raw and frame["advice"]["brightness_mode"] == mode
        assert site_property_turn.property_turn(site.config, frame, lambda: True) == result
        assert len(site.dispatches) == i + 1
    assert site.mock.nodes == site.original


@pytest.mark.parametrize("text,literal,value", [
    ("增加十五个百分点", "十五个百分点", 15), ("现在四成", "四成", 40),
    ("调整到１０％", "１０％", 10), ("调整到105%", "105%", None),
    ("调整到1.5%", "1.5%", None), ("增加-5个百分点", "-5个百分点", None),
    ("调到1e2%", "1e2%", None), ("调到三十五成", "三十五成", None),
])
def test_brightness_mentions_preserve_whole_quantity(text, literal, value):
    assert scores.brightness_mentions(text) == [{"literal": literal, "value": value}]

def test_dark_lamp_power_clarification_is_displayed_without_writing(employee_room):
    site = employee_room
    site.mock.nodes[0]["params"]["p"] = False
    reply = site.post("把阅读灯调亮一点。", "灯1", "clarify", "dark-brightness", power_confirmation_required=True)
    assert "阅读灯当前关着" in reply and len(site.dispatches) == 0


def test_room_kelvin_delta_signed_arithmetic_and_replay(employee_room):
    site = employee_room
    for index, (raw, literal, operator, before, goal, value, action) in enumerate([
        ("给阅读灯的色温加两百开尔文", "两百开尔文", "add", 4000, 4200, 200, "cooler"),
        ("从阅读灯的色温减去２００Ｋ", "２００Ｋ", "subtract", 4200, 4000, 200, "warmer"),
    ]):
        selected = dict(before=before, goal=goal, amount=value, operator=operator, literal=literal)
        reply = site.post(raw, "灯1", action, f"delta-{index}", room_kelvin=selected)
        result = json.loads(reply.split("\n\n")[1])
        assert result["executed"] and result["gateway_ack"] and result["other_properties_unchanged"]
        frame = json.loads(site.frames[-1])
        assert frame["text"] == raw and frame["advice"]["kelvin_operator"] == operator
        assert site_property_turn.property_turn(site.config, frame, lambda: True) == result
        assert len(site.dispatches) == index + 1
    assert site.mock.nodes == site.original


@pytest.mark.parametrize("operator,amount,goal,literal,raw", [
    ("subtract", 200, 4200, "200K", "降低200K"),
    ("add", 200, 4200, "200K", "提高1200K"),
    ("add", 200, 4200, "两百开尔文", "提高一千两百开尔文"),
    ("add", True, 4200, "200K", "提高200K"),
    ("add", 201, 4200, "200K", "提高200K"),
    ("none", 200, 4200, "200K", "提高200K"),
])
def test_malformed_signed_delta_cannot_issue_a_write(employee_room, operator, amount, goal, literal, raw):
    site = employee_room
    site.post(raw, "灯1", "cooler", "bad-delta", room_kelvin=dict(before=4000, goal=goal,
              amount=amount, operator=operator, literal=literal))
    assert not site.dispatches and site.mock.nodes == site.original
