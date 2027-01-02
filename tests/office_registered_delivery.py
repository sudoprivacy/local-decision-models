"""Exercise the unmodified employee route, including scene votes, in a synthetic room.

Run only under the isolated MossWork interpreter with the two pinned release
artifacts. stdin/stdout belong to the offline planner test process. No field
address, employee credentials or field enrollment are accepted from it.
"""

import importlib
import json
import os
import socket
import sys
import threading
from copy import deepcopy
from datetime import UTC, datetime
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace as NS

import office_registered_cases as cases
from office_mixed_employee_native import candidate as candidate
from office_mixed_employee_native import install, model

# The field fixture above extends ldm.__path__ with the current planner modules.
office = importlib.import_module("home_base_office_room")
svc = importlib.import_module("home_base_room_service")

pytest_plugins = ["test_absolute_lamp_field"]
NAMES = ("下班离场", "上班到岗")
FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


def catalog():
    return dict(cases.catalog(), registered_scenes=list(NAMES))


def script():
    for row in cases.equipment():
        if row.kind == 3:
            yield "关闭" + row.name, row.name, False
            yield row.name + "关掉", row.name, False
            yield "打开" + row.name, row.name, True
            yield row.name + "打开", row.name, True
    yield "下班离场", NAMES[0], False
    yield "请执行下班离场", NAMES[0], False
    yield "打开射灯", "射灯", True
    yield "运行下班离场", NAMES[0], False
    yield "上班到岗", NAMES[1], True
    yield "请执行上班到岗", NAMES[1], True
    for text in ("不要执行下班离场", "明天再运行下班离场", "把下班离场写成一句话", "打开筒灯和关闭射灯"):
        yield text, None, None


def expected(initial, target, goal):
    """Separate oracle. Neither this function nor its output enters the planner."""
    result = deepcopy(initial)
    for node in result:
        values = node["params"]
        if node["pt"] == 3 and (node["n"] == target or target in NAMES):
            values["p"] = goal
        if target in NAMES:
            if node["pt"] == 6:
                values["tp"] = values["cp"] = 25 if goal else 0
            if node["pt"] in (7, 13):
                for key in values.keys() - {"0-blp"}:
                    values[key] = goal
    return result


def delta(before, after):
    return sorted(
        (a["id"], k, v)
        for a, b in zip(before, after, strict=True)
        for k, v in b["params"].items()
        if k != "cp" and v != a["params"][k]
    )


def request_answer(obj):
    raw = svc.encoded(obj)
    assert len(raw) < 65536
    sys.__stdout__.buffer.write(raw + b"\n")
    sys.__stdout__.buffer.flush()
    line = sys.__stdin__.buffer.readline(65537)
    if len(line) > 65536 or not line.endswith(b"\n"):
        raise ValueError("invalid_employee_pipe")
    return json.loads(line.decode(), object_pairs_hook=svc.wire._unique)


def make_nodes(lamp_group):
    gw, lamps, _, _, legacy, _ = lamp_group
    assert legacy.config["environment"] == "fixture" and gw.address[0] == "127.0.0.1"
    selected = []
    enrolled = []
    channels = {}
    names = {}
    for i, node in enumerate(cases.equipment()):
        row = lamps[i] if node.kind == 3 else dict(id=201 + i, nt=2, o=True, roomid=201, pt=node.kind)
        state = deepcopy(node.params)
        if node.kind == 6:
            state.update(cp=25, tp=25)
        if node.channels():
            state.update({k: True for k in state.keys() - {"0-blp"}})
            channels[row["id"]] = node.channels()
        row.update(n=node.name, params=state)
        names[row["id"]] = node.name
        selected.append(row)
        enrolled.append(dict(node_id=row["id"], label=node.label, room_id=201, product_type=node.kind))
    assert len(set(names)) == 13 and len(set(names.values())) == 13
    gw.nodes = selected
    return enrolled, names, channels


def fixture(tmp, monkeypatch, request, lamp_group, candidate):
    import site_lamp_status as status
    from site_lamp_turn import device

    monkeypatch.setenv("PROGRAMDATA", str(tmp))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp))
    path = tmp / "office-lamp-binding.json"
    web, _, _ = install(candidate, path, monkeypatch)
    bench = importlib.import_module("office_room_native")
    assert bench.web is web
    review = importlib.import_module("office-lamp.lamp_review")
    planner = importlib.import_module("office-lamp.office_scene_plan")
    monkeypatch.setattr(review, "get_config", lambda: {"configurable": {"__pregel_checkpointer": object()}})
    monkeypatch.setattr(web, "device_progress", lambda *a: None)
    gw, _, _, _, legacy, _ = lamp_group
    cfg = legacy.config
    nodes, names, channels = make_nodes(lamp_group)
    base = {k: cfg[k] for k in ("actor", "thread", "expires_at")}
    owner = Path(cfg["owner_token_file"]).resolve()
    assert owner.is_relative_to(tmp.resolve()) and not owner.is_symlink()
    policy, read = bench._enroll(
        tmp, base, nodes, names, channels, full=True, fixture_owner=svc.sha(owner.read_bytes().strip())
    )
    for k, v in policy.items():
        if k.startswith(("curtain_", "channel_")) or k in ("web_key_file", "model_key_file"):
            cfg[k] = v
    read["additional_lamps"] = {str(v["node_id"]): handle for handle, v in cfg["additional_lamps"].items()}
    key = tmp / "read.key"
    key.write_bytes(os.urandom(32).hex().encode())
    read.update(status_key_file=str(key))
    # Start the native field subprocess only after all temporary enrollments exist.
    turn, installed, gateway, _ = request.getfixturevalue("baseline_bridge")
    assert gw is gateway and turn.field_worker and installed["environment"] == "office"
    turn.call_device = partial(device, run_command=turn.field_worker.run_command)
    turn.read_named_lamps = lambda c: status.named_lamps(c, reader=gw.reader())
    turn.connect_node = lambda _: gw.reader()
    monkeypatch.setattr(status, "registered_gateway_reader", lambda _: gw.reader())
    packets = []
    frames = []
    original = gw.respond

    def respond(query):
        if query.get("method") == "gateway_set.prop":
            packets.append(deepcopy(query["nodes"]))
            if any(n["id"] >= 201 for n in query["nodes"]):
                (item,) = query["nodes"]
                (node,) = (n for n in gw.nodes if n["id"] == item["id"])
                ((k, v),) = item["set"].items()
                assert item["nt"] == 2 and k in node["params"] and node["o"] is True
                with gw.lock:
                    if node["pt"] == 6:
                        assert k == "tp" and type(v) is int and v in (0, 25)
                        node["params"]["cp"] = v
                    else:
                        assert node["pt"] in (7, 13) and k.endswith(("-sp", "-p")) and type(v) is bool
                    node["params"][k] = v
                    gw.mock_commands_sent += 1
                return {"id": query["id"], "result": "ok"}
        return original(query)

    monkeypatch.setattr(gw, "respond", respond)
    service = ThreadingHTTPServer(("127.0.0.1", 0), status.Handler)
    request.addfinalizer(service.server_close)
    service.config = read
    service.auth = b"Bearer " + key.read_bytes()
    worker = threading.Thread(target=service.serve_forever, args=(0.02,), daemon=True)
    worker.start()
    request.addfinalizer(worker.join)
    request.addfinalizer(service.shutdown)
    read.update(port=service.server_port)
    directory = tmp / "LocalDecisionModels/OfficeGateway"
    directory.mkdir(parents=True)
    (directory / "status.json").write_text(json.dumps(read))
    connect = socket.socket.connect

    def local(sock, address):
        if address not in (gw.address, service.server_address, turn.server_address):
            raise RuntimeError("not_a_test_address")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local)
    post = HTTPConnection.request

    def capture(conn, method, url, body=None, headers=None, **kw):
        if conn.port == turn.server_port:
            frames.append(url)
        return post(conn, method, url, body, headers or {}, **kw)

    monkeypatch.setattr(HTTPConnection, "request", capture)

    binding = dict(
        **base,
        host="127.0.0.1",
        port=turn.server_port,
        service_key="test-service",
        web_score_key_file=str(cfg["web_score_key_file"]),
        room_lamp_control=True,
        room_named_lamp_control=True,
        room_batch_control=True,
        room_advice=True,
        status=dict(host="127.0.0.1", port=service.server_port, service_key=key.read_text()),
        registered_scenes=[],
        direct_scene_approvals={},
        channel_control=True,
        curtain_control=True,
        curtain_positions=[0, 25],
        room_batch_contacts=[[r["label"], ch] for r in nodes for ch in channels.get(r["node_id"], ())],
    )
    for family in ("channel", "curtain"):
        for suffix in ("_web_score_key_file", "_policy_sha256"):
            binding[family + suffix] = cfg[family + suffix]
    sample = status.observe_devices(read, for_model=True, include_backlight=True, reader=gw.reader())
    for index, name in enumerate(NAMES):
        recipe = dict(
            id="synthetic-" + str(index),
            name=name,
            steps=[
                dict(targets="room_lamps", goal=bool(index)),
                dict(targets="room_curtains", goal=25 if index else 0),
                dict(targets="room_contacts", goal=bool(index)),
            ],
        )
        rev = planner.prepare(recipe, read, binding, sample)["revision"]
        description = ("关闭四盏灯，窗帘调至0%，断开全部触点", "打开四盏灯，窗帘调至25%，闭合全部触点")[index]
        binding["registered_scenes"].append(dict(recipe, revision=rev, description=description))
        binding["direct_scene_approvals"][recipe["id"]] = planner.direct_approval_key(
            binding, recipe["id"], rev, description
        )
    path.write_text(json.dumps(binding))
    return NS(
        web=web,
        planner=planner,
        binding=binding,
        frames=frames,
        packets=packets,
        query=lambda: gw.reader().query("gateway_get.node"),
    )


def test_signed_employee_room(request, monkeypatch, tmp_path, lamp_group, candidate):
    site = fixture(tmp_path, monkeypatch, request, lamp_group, candidate)
    output = Path(os.environ["LDM_ROOM_PRIVATE_OUTPUT"])
    assert not output.exists() and not output.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    source = tmp_path / "catalog.json"
    blob = svc.encoded(catalog())
    source.write_bytes(blob)
    pin = svc.sha(blob)
    kit = os.environ["LDM_ROOM_KIT_SHA256"]
    revision = site.planner.catalog(site.binding)["revision"]
    seen = set()
    initial = site.query()
    assert len(initial) == 13
    with output.open("xb") as trace:
        for j, (text, target, goal) in enumerate(script()):
            captured = []

            def invoke(messages, *, config):
                assert config["tags"] == ["nostream"] and len(messages) == 2 and messages[1].content == text
                schema, body = messages[0].content.split("\n", 1)
                view = json.loads(body)
                if schema == "residential.scene.steps.v1":
                    assert len(captured) == 1 and captured[0][2]["action"] == "run_scene"
                    req = captured[0][0]
                    assert view["scene"]["id"] == captured[0][2]["scene_id"]
                    packet = dict(steps=view, id=req["id"])
                    votes = request_answer(packet)
                    assert votes["binding"] == svc.wire.digest([packet, votes["votes"]])
                    captured.append([packet, votes])
                    return NS(text=json.dumps(votes["votes"]))
                assert not captured and schema == "residential.room.with_scenes.v1", schema
                obs = view["room"]
                assert len(obs["devices"]) == 13 and view["catalog"] == site.planner.catalog(site.binding)
                req = svc.packet(kit, pin, text, **FLAGS)
                assert req["id"] not in seen
                seen.add(req["id"])
                answer = svc.unpack(req, request_answer(req))
                result = office.registered_reply(
                    req,
                    answer,
                    text,
                    obs,
                    source=source,
                    catalog_pin=pin,
                    kit_pin=kit,
                    room="办公室",
                    now=datetime.now(UTC),
                    scene_directory=view["catalog"],
                    scene_revision=revision,
                )
                captured.append([req, answer, result])
                if result is None:
                    raise ValueError("unsupported_turn")
                return NS(text=json.dumps(result))

            client = model("home-decision-9b", "/v1", "z")
            client.invoke = invoke
            runtime = NS(model=client)
            before = site.query()
            desired = expected(before, target, goal)
            needed = delta(before, desired)
            site.frames.clear()
            site.packets.clear()
            message = f"synthetic-turn-{j}"
            start = perf_counter_ns()
            reply = site.web.route_room(runtime, site.binding, text, message, [])
            elapsed = (perf_counter_ns() - start) / 1e6
            item = reply.result[0]
            after = site.query()
            scene = item.response_metadata.get("office_scene")
            actual = sorted(
                (n["id"], k, v) for packet in site.packets for n in packet for k, v in n["set"].items()
            )
            record = dict(
                j=j,
                model=captured,
                body=item.content,
                scene=scene,
                ms=elapsed,
                expected=needed,
                changed=actual,
                frames=site.frames,
                match=after == desired,
            )
            trace.write(svc.encoded(record) + b"\n")
            trace.flush()
            assert captured and after == desired and actual == needed, (j, str(item.content)[:116], actual)
            vote = captured[0][2]
            if target is None:
                assert vote is None or vote.get("action") not in ("run_scene", "turn_on", "turn_off")
                assert vote and vote["action"] == "hold" and vote["target"] is None
                assert "没有发送设备指令，也没有创建预约" in item.content
            elif target in NAMES:
                assert vote and vote["action"] == "run_scene"
                assert vote["scene_id"] == "synthetic-" + str(NAMES.index(target))
            else:
                assert vote and vote["action"] == ("turn_on" if goal else "turn_off")
                assert vote["target"] == next(n.label for n in cases.equipment() if n.name == target)
                if not needed:
                    assert "已处于请求的状态" in item.content
            assert all(
                type(goal1) is type(goal2)
                for (_, _, goal1), (_, _, goal2) in zip(actual, needed, strict=True)
            )
            if target in NAMES:
                assert scene["complete"] is True and scene["verified_writes"] == len(needed)
                assert scene["at_goal"] == scene["targets"] == 15
                assert len(captured) == 1 + int(bool(needed))
                if needed:
                    assert len(captured[-1][1]["votes"]["steps"]) == len(needed)
            elif needed:
                assert len(needed) == len(site.packets) == 1
                receipt = json.loads(item.content.split("\n\n")[1])
                assert receipt["executed"] is receipt["gateway_ack"] is True
                assert receipt["power_after"] is goal
            if not needed:
                assert not site.packets and not site.frames
            if needed:
                count = len(captured)
                frames = len(site.frames)
                site.web.route_room(runtime, site.binding, text, message, [])
                assert len(captured) == count and len(site.frames) == frames and site.query() == desired
        assert len(seen) == len(list(script())) and site.query() == initial
