"""Opt-in native office replay. No LAN, office identity, live model or user session."""

import hashlib
import importlib
import json
import os
import socket
import subprocess
import threading
import time
from contextlib import ExitStack
from copy import deepcopy
from datetime import UTC, datetime
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from office_room_inputs import records

import ldm

FIELD = Path(ldm.__file__).resolve().parents[2]
REVISION = "7fa1e7d8d5e3ef22a86c0c829a87808f9965b860"


def git(*args):
    return subprocess.check_output(["git", "-C", FIELD, *args], text=True).strip()


if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
    raise RuntimeError("expected_clean_field_checkout")

adapter = importlib.import_module("home_base_office_room")
cases = adapter.load_fixture(os.environ["LDM_ROOM_FIXTURE"], os.environ["LDM_ROOM_FIXTURE_SHA256"])
if [case["record"] for case in cases] != list(records()):
    raise RuntimeError("unexpected_fixture_inputs")
web = importlib.import_module("office-lamp.main")
status = importlib.import_module("site_lamp_status")
turn = importlib.import_module("site_lamp_turn")
MockGateway = importlib.import_module("ldm.home_mock").MockGateway
HOST = "127.0.0.1"

# Fixed synthetic wire expectations, independent of the proposals. Two phrasings per round trip.
NODES = [
    ("灯1", 3, {"p": True, "l": 40, "ct": 4000}),
    ("开关面板1", 13, {"1-sp": True, "2-sp": False, "0-blp": False}),
    ("双路继电器1", 7, {"1-p": True, "2-p": False, "0-blp": False}),
    ("窗帘1", 6, {"cp": 0, "tp": 0, "rs": 1}),
    ("移动照度传感器1", 138, {"mv": False, "luminance": 37}),
]
ROUNDS = [
    (101, "l", 50),
    (101, "ct", 4200),
    (104, "tp", 25),
    (102, "0-blp", True),
    (102, "2-sp", True),
    (103, "0-blp", True),
    (103, "2-p", True),
]


def _enroll(tmp, base, nodes):
    # Temporary keys, policy and SQLite state exist only in the isolated fixture.
    config = dict(base, environment="fixture", ledger=str(tmp / "test.sqlite"))
    read = dict(base, **nodes[0], gateway_identity="synthetic", read_nodes=nodes)
    config.update(target=read, grant="fixture-power", grant_mode="repeatable")

    def make_key(name):
        path = tmp / (name + ".key")
        path.write_bytes(os.urandom(32).hex().encode())
        config[name + "_file"] = str(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    web_key = make_key("web_key")
    make_key("web_score_key")
    approved = dict(physical_target_confirmed=True, manual_control="app")
    contacts, properties = [], []
    for node in nodes[1:3]:
        channels = dict(node, **approved, node_channels=[1, 2])
        contacts.append(dict(channels, channel=2, load="Synthetic bench lamp"))
        properties.append(dict(channels, name=node["label"], property="backlight_on", values=[False, True]))
    for prop, values in (("brightness_percent", [40, 50]), ("color_temperature_kelvin", [4000, 4200])):
        properties.append(dict(nodes[0], **approved, name="阅读灯", property=prop, values=values))
    curtain = dict(
        approved,
        product_type=6,
        property="tp",
        positions=[0, 25],
        room_id=201,
        node_id=104,
        model_key_sha256=make_key("model_key"),
        owner_token_sha256=make_key("owner_token"),
    )
    config["curtain_room_label"] = nodes[3]["label"]
    for name, folder, body in [
        ("channel", "channels", dict(contacts=contacts)),
        ("property", "properties", dict(properties=properties)),
        ("curtain", "curtain", curtain),
    ]:
        policy = dict(
            base,
            **body,
            gateway_identity="synthetic",
            web_key_sha256=web_key,
            web_score_key_sha256=make_key(name + "_web_score_key"),
        )
        path = tmp / "LocalDecisionModels" / folder / "policy.private.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(policy))
        config[name + "_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return config, read


@pytest.fixture
def site(monkeypatch, tmp_path):
    original_connect = socket.socket.connect
    allowed = set()

    def only_fixture(sock, address):
        assert address in allowed
        return original_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", only_fixture)
    for var in ("PROGRAMDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(var, str(tmp_path))
    base = dict(actor="fixture-employee", thread="fixture-room", expires_at=time.time() + 600)
    bindings = [
        dict(label=name, room_id=201, product_type=pt, node_id=i)
        for i, (name, pt, _) in enumerate(NODES, start=101)
    ]
    cfg, read = _enroll(tmp_path, base, bindings)
    profile = tmp_path / "turn.json"
    profile.write_text(json.dumps(cfg))
    packets, frames = [], []
    with ExitStack() as stack:
        gw = stack.enter_context(MockGateway())
        allowed.add(gw.address)
        gw.nodes = [
            dict(
                id=i,
                nt=2,
                pt=pt,
                o=True,
                roomid=201,
                n="阅读灯" if i == 101 else name,
                params=deepcopy(params),
            )
            for i, (name, pt, params) in enumerate(NODES, start=101)
        ]
        normal = gw.respond

        def respond(frame):
            if frame["method"] != "gateway_set.prop":
                return normal(frame)
            packets.append(deepcopy(frame["nodes"]))
            (target,) = frame["nodes"]
            (node,) = (n for n in gw.nodes if n["id"] == target["id"])
            (field,) = target["set"]
            assert target["nt"] == 2 and field in node["params"]
            node["params"].update(target["set"])
            if field == "tp":
                node["params"]["cp"] = target["set"][field]
            return {"id": frame["id"], "result": "ok"}

        monkeypatch.setattr(gw, "respond", respond)
        monkeypatch.setattr(status, "registered_gateway_reader", lambda cfg: gw.reader())
        readers = stack.enter_context(ThreadingHTTPServer((HOST, 0), status.Handler))
        turns = stack.enter_context(ThreadingHTTPServer((HOST, 0), turn.Handler))
        readers.config, readers.auth = read, b"Bearer fixture-read"
        write_key = Path(cfg["web_key_file"]).read_bytes()
        turns.auth, turns.environment = b"Bearer " + write_key, "fixture"
        turns.enrollment, turns.config_path, turns.stop_directory = cfg, profile, None
        for srv in (readers, turns):
            allowed.add(srv.server_address)
            worker = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
            worker.start()
            stack.callback(worker.join)
            stack.callback(srv.shutdown)
        binding = dict(
            base,
            room_advice=True,
            host=HOST,
            port=turns.server_port,
            service_key=write_key.decode(),
            status=dict(host=HOST, port=readers.server_port, service_key="fixture-read"),
            curtain_positions=[0, 25],
        )
        for family in ("channel", "property", "curtain"):
            binding[family + "_control"] = True
            for suffix in ("_web_score_key_file", "_policy_sha256"):
                binding[family + suffix] = cfg[family + suffix]

        original_request = HTTPConnection.request

        def capture(conn, method, url, body=None, headers=None, **kw):
            if conn.port == turns.server_port:
                frames.append((url, body))
            return original_request(conn, method, url, body, headers or {}, **kw)

        monkeypatch.setattr(HTTPConnection, "request", capture)

        def post(url, data):
            conn = HTTPConnection(*turns.server_address, timeout=10)
            try:
                original_request(
                    conn,
                    "POST",
                    url,
                    data,
                    {"Authorization": turns.auth.decode(), "Content-Type": "application/json"},
                )
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        yield SimpleNamespace(
            binding=binding,
            query=lambda: gw.reader().query("gateway_get.node"),
            packets=packets,
            frames=frames,
            post=post,
        )


def _employee(site, index):
    case = cases[index]
    text = case["record"]["text"]
    called = []

    def invoke(messages, *, config):
        schema, data = messages[0].content.split("\n", 1)
        assert schema == "residential.room.observation.v6" and len(messages) == 2
        assert config["tags"] == ["nostream"] and messages[1].content == text
        result = adapter.project(case, text, json.loads(data), room="办公室", now=datetime.now(UTC))
        called.append(result)
        if result is None:
            raise ValueError("no_single_action")
        return SimpleNamespace(text=json.dumps(result))

    model = SimpleNamespace(
        invoke=invoke, model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1"
    )
    req = SimpleNamespace(model=model)
    reply = web.route_room(req, site.binding, text, f"fixture-{index}", []).result[0].content
    assert len(called) == 1, reply
    return reply, called[0]


@pytest.mark.parametrize("number", range(14))
def test_native_round_trip(site, number):
    node, field, goal = ROUNDS[number % 7]
    original = site.query()
    expected = deepcopy(original)
    (target,) = (n["params"] for n in expected if n["id"] == node)
    initial = target[field]
    for offset, value in enumerate((goal, initial)):
        index = 2 * number + offset
        reply, suggestion = _employee(site, index)
        assert suggestion and "\n\n" in reply, reply
        receipt = json.loads(reply.split("\n\n")[1])
        assert receipt["gateway_ack"] is True and receipt["executed"] is True, reply
        assert len(site.frames) == len(site.packets) == offset + 1
        url, data = site.frames[-1]
        body = json.loads(data)
        assert body["text"] == cases[index]["record"]["text"] and body["message"] == f"fixture-{index}"
        assert body["actor"] == site.binding["actor"] and body["thread"] == site.binding["thread"]
        assert url == (
            "/room-curtain-turn"
            if field == "tp"
            else "/channel-turn"
            if field in ("2-sp", "2-p")
            else "/property-turn"
        )
        assert site.packets[-1] == [dict(id=node, nt=2, set={field: value})]
        assert type(site.packets[-1][0]["set"][field]) is type(value)
        target[field] = value
        if field == "tp":
            target["cp"] = value
        assert site.query() == expected
        code, cached = site.post(url, data)
        assert code == 200 and json.loads(cached) == receipt
        changed = json.dumps(dict(body, text=body["text"] + " changed"))
        assert site.post(url, changed)[0] in (400, 403, 409)
        assert site.post(url, json.dumps(dict(body, thread="other-thread")))[0] in (400, 403, 409)
        assert len(site.packets) == offset + 1 and site.query() == expected
    assert site.query() == original


def test_non_writes_and_unrepresentable_plans(site):
    before = site.query()
    for index in range(28, 40):
        _, suggestion = _employee(site, index)
        assert suggestion is None
    assert not site.frames and not site.packets and site.query() == before


@pytest.mark.parametrize("index", [0, 4, 8])
def test_unregistered_signer_never_reaches_wire(site, tmp_path, index):
    family = {0: "property", 4: "curtain", 8: "channel"}[index]
    before = site.query()
    other = tmp_path / "other.key"
    other.write_bytes(os.urandom(32).hex().encode())
    site.binding[family + "_web_score_key_file"] = str(other)
    reply, suggestion = _employee(site, index)
    assert suggestion and len(site.frames) == 1 and '"executed": true' not in reply
    assert not site.packets and site.query() == before
