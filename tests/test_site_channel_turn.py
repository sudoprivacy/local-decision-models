import hashlib
import http.client
import importlib
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm.home_mock import MockGateway

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
site_lamp_turn = importlib.import_module("site_lamp_turn")
site_lamp_status = importlib.import_module("site_lamp_status")
site = importlib.import_module("site_channel_turn")
scores = importlib.import_module("lamp_score_receipt")


@pytest.fixture(params=[7, 13])
def contact(request, tmp_path, monkeypatch):
    pt = request.param
    label = site.TYPES[pt][0] + "1"
    row = dict(
        label=label,
        room_id=201,
        node_id=31,
        channel=2,
        product_type=pt,
        node_channels=[1, 2],
        load="Synthetic bench lamp",
        manual_control="wall",
        physical_target_confirmed=True,
    )
    cfg = dict(
        actor="owner",
        thread="room",
        environment="fixture",
        expires_at=time.time() + 500,
        ledger=str(tmp_path / "turns.sqlite"),
    )
    doc = dict(
        actor="owner",
        thread="room",
        expires_at=cfg["expires_at"],
        gateway_identity="synthetic",
        contacts=[row],
    )
    for name, setting in (("web_key", "web_key_file"), ("web_score_key", "channel_web_score_key_file")):
        key = tmp_path / (name + ".key")
        key.write_bytes((name.encode() + b"-test") * 8)
        cfg[setting] = str(key)
        doc[name + "_sha256"] = hashlib.sha256(key.read_bytes()).hexdigest()
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    path = tmp_path / "LocalDecisionModels/channels/policy.private.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc))
    cfg["channel_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return cfg, row, path


def body(cfg, row, message, goal, before, *, number=2, room_text=None):
    text = room_text or (("闭合" if goal else "断开") + "办公室" + row["label"] + f"第{number}路触点")
    req = dict(actor=cfg["actor"], thread=cfg["thread"], message=message, text=text)
    ctx = scores.policy_context(**req, policy_digest=cfg["channel_policy_sha256"])
    action = "keep" if before == goal else ("close_contact" if goal else "open_contact")
    advice = dict(
        mode="advice",
        model="home-decision-9b",
        executed=False,
        online=True,
        inference_ms=251,
        contact_closed=before,
        model_action=action,
        device_kind="relay_channel" if row["product_type"] == 7 else "panel_channel",
        device_index=1,
        channel=number,
    )
    domain = scores.CHANNEL
    if room_text:
        advice["goal_closed"] = goal
        domain = scores.ROOM_CHANNEL
    return {**req, "advice": scores.sign(cfg["channel_web_score_key_file"], advice, ctx, domain)}


@pytest.fixture
def contact_http(contact, tmp_path, monkeypatch):
    cfg, row, _ = contact
    suffix = site.TYPES[row["product_type"]][1]
    target, sibling = "2-" + suffix, "1-" + suffix
    baseline = {sibling: True, target: False}
    cfg_path = tmp_path / "turn.json"
    cfg_path.write_text(json.dumps(cfg))
    with MockGateway() as gateway, ThreadingHTTPServer(("127.0.0.1", 0), site_lamp_turn.Handler) as service:
        gateway.nodes = [
            dict(id=31, roomid=201, nt=2, pt=row["product_type"], o=True, params=baseline.copy())
        ]
        frames = []
        original = gateway.respond

        def respond(query):
            if query["method"] != "gateway_set.prop":
                return original(query)
            frames.append(query)
            (node,) = query["nodes"]
            assert set(node) == {"id", "nt", "set"} and (node["id"], node["nt"]) == (31, 2)
            assert set(node["set"]) == {target}
            gateway.nodes[0]["params"].update(node["set"])
            return {"id": query["id"], "result": "ok"}

        monkeypatch.setattr(gateway, "respond", respond)
        monkeypatch.setattr(site_lamp_status, "registered_gateway_reader", lambda cfg: gateway.reader())
        service.config_path, service.environment, service.stop_directory = cfg_path, "fixture", None
        service.auth = b"Bearer " + Path(cfg["web_key_file"]).read_bytes()
        worker = threading.Thread(target=service.serve_forever)
        worker.start()

        def post(req, auth=None):
            conn = http.client.HTTPConnection("127.0.0.1", service.server_port, timeout=15)
            try:
                conn.request(
                    "POST",
                    "/channel-turn",
                    json.dumps(req),
                    {"Content-Type": "application/json", "Authorization": auth or service.auth.decode()},
                )
                response = conn.getresponse()
                raw = response.read()
                return response.status, json.loads(raw) if response.status == 200 else None
            finally:
                conn.close()

        try:
            yield cfg, row, cfg_path, gateway, frames, post, baseline, service
        finally:
            service.shutdown()
            worker.join()


@pytest.mark.parametrize("from_room", [False, True])
def test_http_gateway_change_restore_and_scope(contact_http, from_room):
    cfg, row, cfg_path, gateway, frames, post, baseline, _ = contact_http
    close = body(cfg, row, "m1", True, False, room_text="  二号输出现在接上。 " if from_room else None)
    assert post(close, "Bearer wrong")[0] == 403
    for bad in (
        {**close, "actor": "other"},
        {**close, "text": "闭合办公室所有触点"},
        {**close, "message": "unsigned"},
        body(cfg, row, "other-contact", True, False, number=1, room_text="接上第一路" if from_room else None),
    ):
        assert post(bad)[0] == 403
    assert not frames
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(post, [close] * 3))
    assert all(r[0] == 200 for r in results)
    assert len(frames) == 1
    applied = post(close)[1]
    assert applied["status"] == "contact_observed" and applied["gateway_ack"] is True
    assert (
        applied["executed"] is True
        and applied["contact_after"]
        and applied["other_contacts_unchanged"]
    )
    assert post(body(cfg, row, "held", False, False))[1]["status"] == "state_changed"
    assert post(body(cfg, row, "keep", True, True))[1]["status"] == "already_at_state"
    assert post(body(cfg, row, "m1", False, True))[0] == 403
    restored = post(body(cfg, row, "restore", False, True, room_text="再分断二号输出" if from_room else None))[1]
    assert (
        restored["gateway_ack"]
        and restored["contact_after"] is False
        and restored["other_contacts_unchanged"]
    )
    assert gateway.nodes[0]["params"] == baseline and len(frames) == 2
    cfg_path.write_text(json.dumps({k: v for k, v in cfg.items() if k != "channel_policy_sha256"}))
    assert post(close)[0] == 403


@pytest.mark.parametrize("drift", [False, True])
def test_employee_group_channel_scores_and_field_receive_identical_words(contact_http, tmp_path, monkeypatch, drift):
    pytest.importorskip("moss_harness")
    from langchain_core.messages import HumanMessage, SystemMessage

    cfg, row, cfg_path, gateway, frames, post, baseline, service = contact_http
    source = ROOT / "plugins/office-lamp/main.py"
    spec = importlib.util.spec_from_file_location("contact_group_plugin", source, submodule_search_locations=[str(source.parent)])
    web = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, web)
    spec.loader.exec_module(web)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    registration = site.channel_policy_path(cfg)
    doc = json.loads(registration.read_bytes())
    doc["contacts"].append({**row, "channel": 1})
    registration.write_text(json.dumps(doc))
    cfg["channel_policy_sha256"] = hashlib.sha256(registration.read_bytes()).hexdigest()
    cfg_path.write_text(json.dumps(cfg))
    label = row["label"]
    family, wire, _ = site.TYPES[row["product_type"]]
    raw = "  请把这组" + family + "上的所有路都接通，已经通的维持现状。 " + "保持其他房间的设置。" * 25
    assert 256 < len(raw) < 512
    policy = dict(cfg, channel_control=True, room_batch_contacts=[[label, 1], [label, 2]],
                  host="127.0.0.1", port=service.server_port, service_key=service.auth.decode().split()[1])
    gateway.topology = [dict(id=row["node_id"], roomid=row["room_id"], nt=2)]
    status_service = ThreadingHTTPServer(("127.0.0.1", 0), site_lamp_status.Handler)
    status_service.config = dict(cfg, node_id=-1, read_nodes=[row])
    status_service.auth = b"Bearer fixture-read"
    policy["status"] = dict(host="127.0.0.1", port=status_service.server_port, service_key="fixture-read")
    monkeypatch.setattr(web, "registered_model", lambda *_: True)
    scored, sent = [], []

    def invoke(messages, *, config):
        system, human = messages
        assert isinstance(system, SystemMessage) and isinstance(human, HumanMessage)
        schema, observation = system.content.split("\n", 1)
        assert schema == "residential.channel.observation.v1" and human.content == raw
        state = json.loads(observation)
        scored.append((state["channel"], human.content))
        return SimpleNamespace(text=json.dumps(dict(state, model="home-decision-9b", mode="advice", executed=False,
            inference_ms=1, model_action="keep" if state["contact_closed"] else "close_contact")))

    original_post = http.client.HTTPConnection.request
    observations = []
    def capture(conn, method, url, body=None, headers=None, **kw):
        if url == "/room-observation":
            observations.append(json.loads(body)["request_id"])
            if drift and len(observations) == 2:
                # Independent switch changes the previously satisfied contact after the write ACK.
                gateway.nodes[0]["params"]["1-" + wire] = False
        if url == "/channel-turn":
            sent.append(json.loads(body))
        return original_post(conn, method, url, body, headers or {}, **kw)

    monkeypatch.setattr(http.client.HTTPConnection, "request", capture)
    plan = dict(group="全部" + family, action="close_contact", text=raw,
                members=[{"label": label, "channel": str(n)} for n in (1, 2)])
    args = (SimpleNamespace(model=SimpleNamespace(invoke=invoke)), policy, "employee-confirmed", [])
    with status_service:
        worker = threading.Thread(target=status_service.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            reply = web.execute_room_batch(*args, reviewed_plan=plan).result[0]
        finally:
            status_service.shutdown()
            worker.join()
    assert len(set(observations)) == 2
    result = reply.response_metadata["office_batch_readback"]
    assert (result["status"], result["at_goal"]) == (("mismatch", 1) if drift else ("verified", 2))
    assert reply.response_metadata["office_batch_timing"]["verified_writes"] == 1, reply.content
    assert scored == [(1, raw), (2, raw)]
    assert [(r["text"], r["advice"]["goal_closed"], r["advice"]["channel"]) for r in sent] == [(raw, True, 1), (raw, True, 2)]
    assert "已处理" in web.execute_room_batch(*args, reviewed_plan=plan).result[0].content
    assert len(frames) == 1 and len(sent) == 2 and sent[0]["message"] != sent[1]["message"]
    assert post({**sent[1], "text": raw.strip()})[0] == 403
    assert gateway.nodes[0]["params"] == {"1-" + wire: not drift, "2-" + wire: True}
    for wrong_goal, wrong_action in [(False, "keep"), (True, "close_contact")]:
        # The first channel is already closed. Even a valid signature must
        # not turn a contradictory decision into a no-op or an extra write.
        forged = body(cfg, row, "inconsistent", wrong_goal, True, number=1, room_text=raw)
        advice = dict(forged["advice"], model_action=wrong_action)
        for field in ("issued_at", "receipt_context", "signature"):
            del advice[field]
        context = scores.policy_context(cfg["actor"], cfg["thread"], "inconsistent", raw, cfg["channel_policy_sha256"])
        forged["advice"] = scores.sign(cfg["channel_web_score_key_file"], advice, context, scores.ROOM_CHANNEL)
        assert post(forged)[0] == 403
    assert post(body(cfg, row, "oversize", False, True, room_text="开" * 513))[0] == 403
    assert post(body(cfg, row, "restore-group-test", False, True, room_text="把二号输出还原"))[1]["gateway_ack"]
    # The independent change on channel one persists when restoring only channel two.
    assert gateway.nodes[0]["params"] == {**baseline, "1-" + wire: not drift} and len(frames) == 2


def test_sibling_change_ack_loss_and_read_only_reconciliation(contact):
    cfg, row, _ = contact
    suffix = site.TYPES[row["product_type"]][1]
    first, second = "1-" + suffix, "2-" + suffix
    params = {first: True, second: False}
    sent = []

    class Device:
        def query(self, method, identifier):
            return [dict(id=identifier, nt=2, pt=row["product_type"], o=True, params=params.copy())]

    def send(endpoint, node, wire, value):
        sent.append((node, wire, value))
        params.update({wire: value, first: False})
        raise TimeoutError

    def run(req):
        return site.channel_turn(cfg, req, lambda: True, connect=lambda _: Device(), send=send)

    command = body(cfg, row, "one", True, False)
    receipt = run(command)
    assert receipt["status"] == "pending_reconciliation" and receipt["other_contacts_unchanged"] is False
    other = body(cfg, row, "two", False, True)
    assert run(other)["status"] == "previous_turn_unresolved"
    params[first] = True
    readback = run(command)
    assert readback["status"] == "contact_observed" and readback["executed"] is None
    assert readback["gateway_ack"] is None and readback["other_contacts_unchanged"]
    assert run(other)["status"] == "previous_turn_unresolved"
    assert len(sent) == 1
    with closing(sqlite3.connect(cfg["ledger"])) as db:
        [(start, ack, matched)] = db.execute("SELECT dispatch_unix_ms,ack_unix_ms,matched_unix_ms "
                                            "FROM node_write_timing").fetchall()
        assert ack is None and start <= matched


@pytest.mark.parametrize("restore_delay,matched_ms", [
    (0, 0), (0.06, 100), (0.18, 250), (1.65, 1750), (2, 2000), (2.6, 2750),
])
def test_delayed_ack_readback_and_later_restore_use_only_one_write_each(contact, monkeypatch, restore_delay, matched_ms):
    cfg, row, _ = contact
    suffix = site.TYPES[row["product_type"]][1]
    target, sibling = "2-" + suffix, "1-" + suffix
    state = {target: False, sibling: False}
    commands = []
    clock = [0]
    delay = [15]

    class Device:
        def query(self, method, identifier):
            if commands and clock[0] >= commands[-1][1]:
                state[target] = commands[-1][0]
            return [dict(id=identifier, nt=2, pt=row["product_type"], o=True, params=state.copy())]

    def send(endpoint, node, wire, value):
        commands.append((value, clock[0] + delay[0]))
        return True

    # Advance the observation clock without sleeping in the test.
    from types import SimpleNamespace
    epoch = time.time()
    monkeypatch.setattr(site, "time", SimpleNamespace(
        time=lambda: epoch + clock[0], monotonic=lambda: clock[0],
        sleep=lambda dt: clock.__setitem__(0, clock[0] + dt)))

    def run(req):
        return site.channel_turn(cfg, req, lambda: True, connect=lambda _: Device(), send=send)

    close = body(cfg, row, "closed", True, False)
    assert run(close)["status"] == "pending_reconciliation"
    assert clock[0] == 6
    clock[0] = 16
    delay[0] = restore_delay
    undo = run(body(cfg, row, "restore", False, True))
    assert undo["status"] == "contact_observed" and undo["contact_after"] is False
    original = run(close)
    assert original["executed"] is True and original["contact_after"] is True
    assert commands == [(True, 15), (False, 16 + restore_delay)]
    with closing(sqlite3.connect(cfg["ledger"])) as db:
        timings = db.execute("SELECT dispatch_unix_ms,ack_unix_ms,matched_unix_ms FROM node_write_timing "
                             "ORDER BY dispatch_unix_ms").fetchall()
    assert [(ack - start, matched - ack) for start, ack, matched in timings] == [(0, 16_000), (0, matched_ms)]
    with closing(sqlite3.connect(cfg["ledger"])) as db:
        key = json.dumps([cfg["actor"], cfg["thread"], "restore"])
        samples = db.execute("SELECT started_unix_ms, received_unix_ms, target_matched, all_matched "
                             "FROM node_readback_samples WHERE message=? ORDER BY rowid", (key,)).fetchall()
    assert samples[-1][1] - timings[-1][1] == matched_ms
    assert all(begin <= end for begin, end, *_ in samples)
    assert [s[2:] for s in samples] == [(0, 0)] * (len(samples) - 1) + [(1, 1)]


@pytest.mark.parametrize("fault,should_retry", [
    (site.DomainError("gateway_timeout"), True),
    (site.DomainError("gateway_connection_closed"), True),
    (ConnectionResetError(), True),
    (site.DomainError("gateway_request_rejected"), False),
    (ValueError("different node"), False),
])
def test_only_transient_post_write_read_failure_retries(tmp_path, monkeypatch, fault, should_retry):
    clock = [0.0]
    monkeypatch.setattr(site, "time", SimpleNamespace(
        time=lambda: 100 + clock[0], monotonic=lambda: clock[0],
        sleep=lambda dt: clock.__setitem__(0, clock[0] + dt)))
    writes, reads = [], []

    def send(reader, node, wire, goal):
        writes.append((node, wire, goal))
        return True

    def read(reader, binding):
        if not writes:
            return {"1-sp": False, "2-sp": False}
        reads.append(clock[0])
        if len(reads) == 1:
            clock[0] += 0.08
            raise fault
        return {"1-sp": True, "2-sp": False}

    cfg = {"ledger": str(tmp_path / "turns.sqlite")}
    result = site.observed_node_turn(
        cfg, {"gateway_identity": "synthetic", "node_id": 31},
        dict(actor="worker", thread="room", message="first"), ["first"],
        "1-sp", True, {"executed": False}, lambda row: None, send, read,
        lambda: True, lambda _: None, property_turn=False)
    assert writes == [(31, "1-sp", True)]
    assert reads == ([0, 0.1] if should_retry else [0])
    assert result["status"] == ("contact_observed" if should_retry else "pending_reconciliation")
    assert result["executed"] is (True if should_retry else None)


def test_mesh_wait_releases_ledger_and_preserves_a_completed_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    waiting, resume = threading.Event(), threading.Event()
    config = {"ledger": str(tmp_path / "shared.sqlite")}
    states = {31: False, 32: False}
    writes = []

    def sleep(_delay):
        waiting.set()
        assert resume.wait(5)

    monkeypatch.setattr(site, "time", SimpleNamespace(time=time.time, monotonic=time.monotonic, sleep=sleep))

    def send(endpoint, node, wire, goal):
        writes.append((node, goal))
        if len(writes) > 1:
            states[node] = goal
        return True

    def change(node, message, goal):
        binding = dict(gateway_identity="synthetic", node_id=node)
        request = dict(actor="employee", thread="room", message=message)
        return site.observed_node_turn(
            config, binding, request, [message, node, goal], "0-blp", goal, {"executed": False},
            lambda r: r["node_id"], send, lambda endpoint, _: {"0-blp": states[endpoint]},
            lambda: True, lambda _: None, property_turn=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        original = pool.submit(change, 31, "first", True)
        try:
            assert waiting.wait(5)
            with closing(sqlite3.connect(config["ledger"])) as db:
                assert db.execute("SELECT ack_unix_ms FROM node_write_timing").fetchone()[0] is not None
            assert pool.submit(change, 32, "other", True).result(timeout=3)["executed"] is True
            states[31] = True  # The slow device finally reports the first change.
            replay = change(31, "first", True)
            assert replay["executed"] is True
            assert change(31, "reverse", False)["executed"] is True
        finally:
            resume.set()
        assert original.result(timeout=5) == replay
    assert states == {31: False, 32: True}
    assert writes == [(31, True), (32, True), (31, False)]


def test_five_distinct_nodes_wait_without_occupying_five_gateway_slots(tmp_path, monkeypatch):
    """Count a connection and its read as one visit, including post-ACK polls."""
    config = {"ledger": str(tmp_path / "waves.sqlite")}
    wire = "1-sp"
    gate = threading.Barrier(5)
    first_three = threading.Event()
    resume = threading.Event()
    mutex = threading.Lock()
    active = peak = 0
    issued = set()
    reported = set()
    calls = []
    monkeypatch.setattr(site, "READBACK_OFFSETS_SECONDS", (0, 0.1, 0.25, 0.5))

    def change(node):
        nonlocal active, peak
        reads = 0

        def read(endpoint, _binding):
            nonlocal active, peak, reads
            reads += 1
            with mutex:
                active += 1
                peak = max(peak, active)
                if active == 3:
                    first_three.set()
            try:
                if reads == 1:
                    assert resume.wait(5)
                # Mesh reports the new position on the second post-ACK poll.
                if reads >= 4 and endpoint in issued:
                    reported.add(endpoint)
                return {wire: endpoint in reported}
            finally:
                with mutex:
                    active -= 1

        def send(endpoint, number, channel, goal):
            assert endpoint == number == node and channel == wire and goal
            calls.append(node)
            issued.add(node)
            return True

        gate.wait(5)
        return site.observed_node_turn(
            config, {"gateway_identity": "fixture", "node_id": node},
            {"actor": "employee", "thread": "room", "message": str(node)},
            [str(node), node], wire, True, {"executed": False}, lambda row: row["node_id"],
            send, read, lambda: True, lambda _: None, property_turn=False,
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(change, n) for n in range(1, 6)]
        try:
            assert first_three.wait(5)
            assert not site._NODE_IO.acquire(blocking=False)
        finally:
            resume.set()
        assert all(f.result(timeout=10)["executed"] for f in tasks)
    assert active == 0 and peak == 3
    assert sorted(calls) == [1, 2, 3, 4, 5]
    with closing(sqlite3.connect(config["ledger"])) as db:
        assert db.execute("SELECT count(*) FROM contact_turns WHERE pending=0").fetchone()[0] == 5


@pytest.mark.parametrize("competing", ["other_node", "same_node", "same_message"])
def test_initial_node_read_can_overlap_and_is_rechecked_after_competing_turn(tmp_path, competing):
    config = {"ledger": str(tmp_path / "overlap.sqlite")}
    wire = "1-sp"
    states = {31: False, 32: False}
    first_read, resume = threading.Event(), threading.Event()
    writes = []

    def change(node, message, *, pause=False):
        reads = 0

        def read(endpoint, _binding):
            nonlocal reads
            reads += 1
            value = states[endpoint]
            if pause and reads == 1:
                first_read.set()
                assert resume.wait(5)
            return {wire: value}

        def send(_endpoint, node_id, _wire, goal):
            writes.append(node_id)
            states[node_id] = goal
            return True

        return site.observed_node_turn(
            config, {"gateway_identity": "fixture", "node_id": node},
            {"actor": "employee", "thread": "room", "message": message},
            [message, node], wire, True, {"executed": False}, lambda row: row["node_id"], send, read,
            lambda: True, lambda _: None, property_turn=False,
        )

    other_node = 32 if competing == "other_node" else 31
    other_message = "first" if competing == "same_message" else "next"
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(change, 31, "first", pause=True)
        try:
            assert first_read.wait(5)
            second = workers.submit(change, other_node, other_message).result(timeout=3)
            assert second["status"] == "contact_observed"
        finally:
            resume.set()
        receipt = first.result(timeout=5)
    if competing == "same_node":
        assert receipt["status"] == "already_at_state" and receipt["executed"] is False
    elif competing == "same_message":
        assert receipt == second
    else:
        assert receipt["status"] == "contact_observed"
    assert writes == ([32, 31] if competing == "other_node" else [31])


def test_unknown_load_expired_policy_and_missing_sibling(contact):
    cfg, row, path = contact
    doc = json.loads(path.read_bytes())
    for unresolved in ({"load": ""}, {"physical_target_confirmed": False}, {"manual_control": None}):
        path.write_text(json.dumps({**doc, "contacts": [{**row, **unresolved}]}))
        cfg["channel_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(PermissionError):
            site.channel_policy(cfg)
    path.write_text(json.dumps({**doc, "expires_at": 0}))
    cfg["channel_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(PermissionError):
        site.channel_policy(cfg)

    class Incomplete:
        def query(self, *_):
            prop = "2-" + site.TYPES[row["product_type"]][1]
            return [{"id": 31, "pt": row["product_type"], "o": True, "params": {prop: True}}]

    with pytest.raises(ValueError):
        site.read_contacts(Incomplete(), row)


@pytest.mark.skipif(sys.platform != "win32", reason="office MSI profile loader is Windows-native")
def test_installer_requires_matching_inventory_and_protected_score_key(contact, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "packaging/office-windows"))
    import office_site
    import provision_office_lamp_credentials

    cfg, row, _ = contact
    # ACL behavior is covered by the native credential tests. Record every path required by this loader.
    checked = []
    monkeypatch.setattr(provision_office_lamp_credentials, "require_private_paths", checked.extend)
    status = tmp_path / "status.key"
    status.write_bytes(b"unique status key" * 4)
    node = {k: row[k] for k in ("label", "room_id", "node_id", "product_type")}
    doc = dict(
        schema_version=1,
        actor=cfg["actor"],
        thread=cfg["thread"],
        expires_at=cfg["expires_at"],
        status_key_file=status.name,
        target=dict(gateway_identity="synthetic", room_id=201, node_id=101, product_type=3),
        read_nodes=[node],
        channel_control=dict(
            web_key_file=Path(cfg["web_key_file"]).name,
            web_score_key_file=Path(cfg["channel_web_score_key_file"]).name,
        ),
    )
    profile = tmp_path / "demo.json"
    profile.write_text(json.dumps(doc))
    turn = office_site.validated_configs(profile)["turn"]
    assert turn["channel_policy_sha256"] == cfg["channel_policy_sha256"]
    assert "lamp_cli" not in turn and "model_origin" not in turn
    assert tmp_path / "LocalDecisionModels/channels/policy.private.json" in checked
    assert Path(turn["channel_web_score_key_file"]) in checked
    profile.write_text(json.dumps({**doc, "read_nodes": [{**node, "label": node["label"] + "2"}]}))
    with pytest.raises(ValueError, match="inventory"):
        office_site.validated_configs(profile)
    profile.write_text(
        json.dumps({**doc, "channel_control": {**doc["channel_control"], "web_score_key_file": status.name}})
    )
    with pytest.raises(ValueError, match="distinct"):
        office_site.validated_configs(profile)


def test_reuse_commissioned_contacts_in_repeatable_room(contact, tmp_path):
    cfg, row, old_path = contact
    original = json.loads(old_path.read_bytes())
    parent = "a" * 64
    proof = tmp_path / "approved"
    proof.write_text(parent, encoding="ascii")
    cfg.update(grant_lifetime="until_revoked", expires_at=None, approval_digest=parent,
               approval_file=str(proof), channel_registration=parent)
    doc = {**original, "expires_at": None, "parent_approval_sha256": parent}
    path = site.channel_policy_path(cfg)
    path.write_text(json.dumps(doc))
    cfg["channel_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert site.channel_policy(cfg)["contacts"] == [row]
    assert json.loads(old_path.read_bytes()) == original
    proof.unlink()
    with pytest.raises(PermissionError):
        site.channel_policy(cfg)
