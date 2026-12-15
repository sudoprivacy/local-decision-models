"""Field control regressions with synthetic device state and no physical gateway."""

import hashlib
import http.client
import json
import sqlite3
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import site_curtain_turn as site
import site_lamp_status
import site_lamp_turn

from ldm.home_mock import MockGateway


@pytest.fixture
def field(tmp_path, monkeypatch):
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    folder = tmp_path / "LocalDecisionModels/curtain"
    folder.mkdir(parents=True)
    cfg = dict(
        actor="owner",
        thread="demo",
        environment="fixture",
        ledger=str(tmp_path / "db"),
        expires_at=time.time() + 300,
    )
    policy = dict(
        actor="owner",
        thread="demo",
        product_type=6,
        property="tp",
        positions=[0, 5, 25],
        room_id=100,
        node_id=10,
        gateway_identity="synthetic",
        physical_target_confirmed=True,
        manual_control="wall",
        expires_at=cfg["expires_at"],
    )
    for key in ("web_key", "model_key", "owner_token"):
        path = tmp_path / key
        path.write_bytes(key.encode() * 16)
        cfg[key + "_file"] = str(path)
        policy[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path = folder / "policy.private.json"
    path.write_text(json.dumps(policy))
    cfg["curtain_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return cfg, path


class Curtain:
    def __init__(self):
        self.params = {"cp": 0, "tp": 0, "rs": 1}
        self.online = True
        self.sent = []
        self.arrive = True
        self.lose_ack = False
        self.port, self.host, self.timeout = 65443, "127.0.0.1", 2

    def query(self, method, node):
        assert (method, node) == ("gateway_get.node", 10)
        return [{"id": node, "nt": 2, "pt": 6, "o": self.online, "params": self.params.copy()}]

    def exchange(self, host, port, request, timeout):
        assert (host, port) == (self.host, self.port)
        self.sent.append(request)
        goal = request["nodes"][0]["set"]["tp"]
        self.params["tp"] = goal
        if self.arrive:
            self.params["cp"] = goal
        if self.lose_ack:
            raise TimeoutError
        return {"id": 2, "result": "ok"}


def test_room_read_staging_cannot_carry_a_control_enrollment(tmp_path, monkeypatch):
    import office_inventory
    import provision_office_lamp_credentials as credentials

    folder = tmp_path / "read-profile"
    folder.mkdir()
    path = folder / "site.json"
    (tmp_path / "enrolled.json").write_text(json.dumps({"profile": str(path)}))
    monkeypatch.setattr(credentials, "require_private_paths", lambda paths: None)
    cfg = dict(
        actor="demo",
        thread="bound",
        expires_at=time.time() + 120,
        gateway_identity="test",
        room_id=10,
        node_id=11,
        product_type=3,
    )
    profile = {k: cfg[k] for k in ("actor", "thread", "expires_at")}
    profile["target"] = {k: cfg[k] for k in ("gateway_identity", "room_id", "node_id", "product_type")}
    for key in ("curtain_control", "control"):
        path.write_text(json.dumps({**profile, key: {}}))
        with pytest.raises(ValueError, match="read-only"):
            office_inventory.stage(tmp_path, cfg, [])
    path.write_text(json.dumps(profile))
    assert office_inventory.stage(tmp_path, cfg, []).startswith("room-read-")


@pytest.mark.parametrize("case", ["execute", "wrong_scene", "wrong_vote", "withdrawn", "revoked_during_score",
                                  "changed_identity", "unregistered", "untrusted_goal"])
def test_field_owned_scene_uses_existing_motor_grant_and_original_words(field, tmp_path, monkeypatch, case):
    import office_scene_plan as planner
    import site_scene_curtain as scenes

    cfg, _ = field
    entry = {"id": "s1", "name": "Evening", "description": "Synthetic scene", "revision": "e" * 64,
             "steps": [{"targets": "room_curtains", "goal": 5}]}
    active = dict(actor=cfg["actor"], thread=cfg["thread"], room_batch_control=True, curtain_control=True,
                  curtain_policy_sha256=cfg["curtain_policy_sha256"], registered_scenes=[entry])
    binding = tmp_path / "bound.json"
    binding.write_text(json.dumps(active))
    status = {"gateway_identity": "synthetic", "read_nodes": [
        {"product_type": 6, "room_id": 100, "node_id": 10, "label": "test motor"}]}
    record = scenes.registration(binding, cfg, status, entry)
    if case == "changed_identity":
        record["node_id"] += 1
    if case != "unregistered":
        scenes.registration_path(cfg, entry["id"], entry["revision"]).write_text(json.dumps(record))
    catalog = planner.catalog(active)
    proof = dict(scene_id=entry["id"], catalog_revision=catalog["revision"], revision=entry["revision"])
    body = dict(actor=cfg["actor"], thread=cfg["thread"], message="scene-message", text="  运行登记好的晚间场景  ", scene=proof)
    motor = Curtain()
    monkeypatch.setattr(site, "exchange", motor.exchange)
    phases = []

    def score(config, text, schema, frame):
        assert text == body["text"] and config is cfg
        phases.append(schema)
        advice = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=3, revision=frame["revision"])
        if schema == "residential.scene.catalog.v1":
            assert frame == catalog
            return dict(advice, action="delegate" if case == "wrong_scene" else "run_scene", scene_id="s1")
        assert schema == "residential.scene.steps.v1"
        step, = frame["steps"]
        assert step == dict(label="test motor", property="position_percent", channel=None, before=0, goal=5)
        if case == "revoked_during_score":
            binding.write_text(json.dumps({**active, "registered_scenes": []}))
        return dict(advice, scene_id="s1", observed_at=frame["observed_at"],
                    steps=[dict(step, action="keep" if case == "wrong_vote" else "position")])

    def submit():
        return scenes.run(cfg, body, lambda: True, score, connect=lambda _: motor)

    if case == "withdrawn":
        binding.write_text(json.dumps({**active, "registered_scenes": []}))
    if case == "untrusted_goal":
        proof["goal"] = 25
    if case in ("withdrawn", "unregistered", "revoked_during_score", "changed_identity", "untrusted_goal"):
        with pytest.raises((PermissionError, ValueError)):
            submit()
        assert motor.sent == []
    elif case != "execute":
        assert submit()["executed"] is False and motor.sent == []
    else:
        first = submit()
        assert first["gateway_ack"] is first["executed"] is True and first["position_after"] == first["target_after"] == 5
        assert submit() == first and len(motor.sent) == 1
        assert phases == ["residential.scene.catalog.v1", "residential.scene.steps.v1"]


def test_room_staging_preserves_existing_names_and_scope():
    from office_inventory import read_targets

    nodes = [{"id": i, "pt": pt} for i, pt in [(3, 3), (4, 3), (5, 6), (6, 888)]]
    inventory = {"nodes": nodes, "rooms": [{"id": 1}, {"id": 2}]}
    topology = [{"id": n["id"], "nt": 2, "roomid": 2 if n["id"] == 5 else 1} for n in nodes]
    original = {"room_id": 1, "product_type": 3, "node_id": 4, "label": "色温灯1"}
    cfg = {**original, "read_nodes": [original]}
    assert read_targets(inventory, topology, cfg) == [
        {"room_id": 1, "product_type": 3, "node_id": 3, "label": "色温灯2"}, original,
    ]
    topology[1]["roomid"] = 2
    with pytest.raises(ValueError, match="existing target"):
        read_targets(inventory, topology, cfg)


def test_curtain_scene_selection_overlaps_initial_read_and_replays_receipt(field, monkeypatch):
    cfg, _ = field
    motor = Curtain()
    monkeypatch.setattr(site, "exchange", motor.exchange)
    reading, scoring = threading.Event(), threading.Event()
    reads = []
    request = dict(actor=cfg["actor"], thread=cfg["thread"], message="scene", text="Run Evening")

    def connect(_):
        reads.append(motor.params["cp"])
        if len(reads) == 1:
            reading.set()
            assert scoring.wait(2)
        return motor

    def select():
        scoring.set()
        assert reading.wait(2)
        return 7

    def member(_cfg, raw, schema, state):
        assert raw == request["text"] and state["position"] == 0
        assert schema == "residential.curtain.observation.v1"
        return dict(model_action="set_position", proposed_position=5, position_before=0, inference_ms=3)

    def run(select_scene):
        return site.curtain_turn(cfg, request, member, lambda: True, connect=connect, signed_goal=5,
                                 raw_request=True, source_scope={"scene": "evening"}, select_scene=select_scene)

    result = run(select)
    assert result["status"] == "position_observed" and result["model_ms"] == 10
    assert run(lambda: pytest.fail("already recorded")) == result
    assert len(reads) == 2 and len(motor.sent) == 1


def test_moving_curtain_does_not_wait_for_pending_scene_lookup(field):
    cfg, _ = field
    motor = Curtain()
    motor.params["tp"] = 5
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow_lookup():
        calls.append("lookup")
        started.set()
        if not release.wait(5):
            calls.append("waited for slow model")
        return 1

    def read(_):
        assert started.wait(2)
        return motor

    def submit(message, lookup):
        request = dict(actor=cfg["actor"], thread=cfg["thread"], message=message, text="Run Evening")
        return site.curtain_turn(cfg, request, lambda *_: pytest.fail("moving motor"), lambda: True,
                                 connect=read, signed_goal=5, raw_request=True, select_scene=lookup)

    try:
        assert submit("moving", slow_lookup)["status"] == "in_motion"
        assert submit("still-moving", lambda: pytest.fail("speculative worker already busy"))["status"] == "in_motion"
        assert not release.is_set()
    finally:
        release.set()
        site._scene_worker.submit(lambda: None).result(timeout=2)
    assert calls == ["lookup"] and not motor.sent


@pytest.fixture
def demo(field, monkeypatch):
    cfg, path = field
    motor = Curtain()
    monkeypatch.setattr(site, "exchange", motor.exchange)

    def call(message="first", goal=5, *, score=None, request=None, active=lambda: True):
        def decide(config, text, schema, state):
            assert schema == "residential.curtain.observation.v1"
            assert text == f"把办公室窗帘调到{goal}%"
            return dict(
                model_action="keep" if state["position"] == goal else "set_position",
                proposed_position=goal,
                position_before=state["position"],
                inference_ms=1,
            )

        body = dict(actor="owner", thread="demo", message=message, text=f"把办公室窗帘调到{goal}%")
        return site.curtain_turn(
            cfg,
            {**body, **(request or {})},
            score or decide,
            active,
            connect=lambda _: motor,
            settle_seconds=0,
        )

    return call, motor


@pytest.mark.parametrize(("action", "proposal", "expected", "status"), [
    ("clarify", None, None, "action_held"),
    ("set_position", True, None, "action_held"),
    ("set_position", 25, 5, "action_held"),
    ("keep", None, None, "already_at_position"),
    ("set_position", 37, None, "forbidden"),
])
def test_raw_curtain_turn_validates_model_and_preserves_initial_state(field, action, proposal, expected, status):
    cfg, _ = field
    motor = Curtain()
    body = {"actor": "owner", "thread": "demo", "message": "raw-request", "text": "请处理这幅帘子的开度。"}
    scored = []

    def score(_config, text, _schema, observation):
        scored.append(text)
        return dict(position_before=observation["position"], proposed_position=proposal,
                    model_action=action, inference_ms=3)

    def call():
        return site.curtain_turn(cfg, body, score, lambda: True, raw_request=True, signed_goal=expected,
                                 connect=lambda _: motor, send=lambda *_: pytest.fail("unexpected movement"))

    if status == "forbidden":
        with pytest.raises(PermissionError):
            call()
    else:
        receipt = call()
        assert receipt["status"] == status and receipt["executed"] is False
        assert call() == receipt
    assert scored == [body["text"]]
    assert motor.params["cp"] == motor.params["tp"] == 0


def test_move_duplicate_and_explicit_return_to_baseline(demo):
    call, motor = demo
    moved = call()
    assert moved["executed"] is True and moved["position_after"] == 5 and moved["gateway_ack"]
    assert call() == moved
    assert motor.sent == [
        {"id": 2, "method": "gateway_set.prop", "nodes": [{"id": 10, "nt": 2, "set": {"tp": 5}}]}
    ]
    assert call("keep")["status"] == "already_at_position"
    assert call("restore", 0)["position_after"] == 0
    assert len(motor.sent) == 2


def test_repeatable_room_runs_full_position_range_and_returns_to_baseline(field, demo, tmp_path):
    config, initial = field
    call, motor = demo
    parent = hashlib.sha256(b"original room").hexdigest()
    proof = tmp_path / "original.approved"
    proof.write_text(parent, encoding="ascii")
    config.update(grant_lifetime="until_revoked", approval_file=str(proof), approval_digest=parent,
                  curtain_registration=parent, expires_at=None)
    record = {**json.loads(initial.read_bytes()), "positions": list(range(101)),
              "parent_approval_sha256": parent, "expires_at": None}
    issued = site.curtain_policy_path(config)
    issued.write_text(json.dumps(record), encoding="utf-8")
    config["curtain_policy_sha256"] = hashlib.sha256(issued.read_bytes()).hexdigest()
    for goal in (70, 100, 0):
        result = call(f"move-{goal}", goal)
        assert result["executed"] and result["gateway_ack"] and result["position_after"] == goal
    assert len(motor.sent) == 3
    assert json.loads(initial.read_bytes())["positions"] == [0, 5, 25]


@pytest.mark.parametrize("lose_ack", [True, False])
def test_target_echo_is_not_arrival_and_reconciliation_never_repeats(demo, lose_ack):
    call, motor = demo
    motor.arrive, motor.lose_ack = False, lose_ack
    result = call()
    assert result["executed"] is None and result["position_after"] == 0 and result["target_after"] == 5
    assert result["status"] == "pending_reconciliation"
    measured = result["motor_timing_ms"]
    assert ("gateway_ack" in measured) is (not lose_ack)
    original_wall = result["motor_unix_ms"]
    assert set(original_wall) == ({"dispatch"} if lose_ack else {"dispatch", "gateway_ack"})
    assert "first_target_report" in measured
    assert "first_position_change" not in measured and "arrival_observed" not in measured
    assert call("second", 25)["status"] == "previous_turn_unresolved"
    assert call() == result
    motor.params["cp"] = 5
    reconciled = call()
    assert reconciled["status"] == "position_observed" and reconciled["executed"] is (
        None if lose_ack else True
    )
    assert len(motor.sent) == 1
    # Reconciliation observed arrival in a later request, outside the original clock.
    assert reconciled["motor_timing_ms"] == measured
    wall = reconciled["motor_unix_ms"]
    assert {k: v for k, v in wall.items() if k != "arrival_observed"} == original_wall
    assert isinstance(wall["arrival_observed"], int)


@pytest.mark.parametrize(("motion_at", "arrival_at", "read_ms", "first_motion_ms", "arrival_ms"), [
    (0.2, 0.7, 0, 266, 766),
    (2.2, 3.2, 0, 2516, 3516),
    (0.6, 0.9, 80, 676, 1006),
])
def test_curtain_distinguishes_ack_target_motion_and_arrival(
    field, monkeypatch, motion_at, arrival_at, read_ms, first_motion_ms, arrival_ms
):
    config, _ = field
    motor = Curtain()
    motor.arrive = False
    clock = 0.0

    def advance(seconds):
        nonlocal clock
        clock += seconds
        if motor.sent:
            if clock >= arrival_at:
                motor.params["cp"] = 5
            elif clock >= motion_at:
                motor.params["cp"] = 2

    def exchange(*args):
        advance(0.016)
        return motor.exchange(*args)

    original_query = motor.query

    def query(*args):
        if motor.sent:
            advance(read_ms / 1000)
        return original_query(*args)

    monkeypatch.setattr(motor, "query", query)
    epoch = int(time.time())
    monkeypatch.setattr(site, "time", SimpleNamespace(time=lambda: epoch + clock, monotonic=lambda: clock, sleep=advance))
    monkeypatch.setattr(site, "exchange", exchange)
    body = dict(actor="owner", thread="demo", message="timed", text="把办公室窗帘调到5%")
    advice = dict(model_action="set_position", position_before=0, proposed_position=5, inference_ms=3)

    def call():
        return site.curtain_turn(config, body, lambda *_: advice, lambda: True, connect=lambda _: motor)

    receipt = call()
    assert receipt["motor_timing_ms"] == {
        "gateway_ack": 16, "first_target_report": 16 + read_ms,
        "first_position_change": first_motion_ms, "arrival_observed": arrival_ms,
    }
    assert receipt["executed"] is True and receipt["position_after"] == 5
    assert receipt["motor_unix_ms"] == {
        "dispatch": epoch * 1000, "gateway_ack": epoch * 1000 + 16, "arrival_observed": epoch * 1000 + arrival_ms,
    }
    advance(10)
    assert call() == receipt and len(motor.sent) == 1


def test_curtain_ack_is_committed_before_first_arrival_read(field, demo, monkeypatch):
    config, _ = field
    call, motor = demo
    original_query = motor.query
    samples = []

    def query(method, node):
        if motor.sent and not samples:
            with closing(sqlite3.connect(Path(config["ledger"]).as_uri() + "?mode=ro", uri=True)) as db:
                raw, pending = db.execute("SELECT receipt,pending FROM curtain_turns").fetchone()
            samples.append((json.loads(raw), pending))
        return original_query(method, node)

    monkeypatch.setattr(motor, "query", query)
    final = call()
    (at_ack, pending), = samples
    assert pending and at_ack["gateway_ack"] is True and at_ack["executed"] is None
    assert set(at_ack["motor_unix_ms"]) == {"dispatch", "gateway_ack"}
    assert final["executed"] is True and "arrival_observed" in final["motor_unix_ms"]
    assert all(final["motor_unix_ms"][k] == v for k, v in at_ack["motor_unix_ms"].items())


def test_reconcile_legacy_curtain_receipt_only_dates_new_observation(field, demo):
    config, _ = field
    call, motor = demo
    motor.arrive = False
    assert call()["status"] == "pending_reconciliation"
    with closing(sqlite3.connect(config["ledger"])) as db, db:
        raw, = db.execute("SELECT receipt FROM curtain_turns").fetchone()
        legacy = json.loads(raw)
        legacy.pop("motor_unix_ms")
        db.execute("UPDATE curtain_turns SET receipt=?", (json.dumps(legacy),))
    motor.params["cp"] = 5
    final = call()
    assert final["status"] == "position_observed" and set(final["motor_unix_ms"]) == {"arrival_observed"}
    assert call() == final and len(motor.sent) == 1


def test_ack_at_wrong_stopped_position_allows_a_distinct_restore_without_resending(demo, field, monkeypatch):
    call, motor = demo
    assert call("first-move", 5)["position_after"] == 5
    exchange = site.exchange

    def stop_elsewhere(*args):
        ack = exchange(*args)
        motor.params.update(cp=3, tp=3)
        return ack

    monkeypatch.setattr(site, "exchange", stop_elsewhere)
    pending = call("second-move", 25)
    assert pending["gateway_ack"] and pending["executed"] is None and pending["position_after"] == 3
    monkeypatch.setattr(site, "exchange", exchange)
    restored = call("restore", 0)
    assert restored["executed"] is True and restored["position_after"] == 0
    stopped = call("second-move", 25)
    assert stopped["status"] == "position_not_reached" and stopped["confirmed_stopped_at"] == 3
    assert stopped["executed"] is None
    assert [wire["nodes"][0]["set"]["tp"] for wire in motor.sent] == [5, 25, 0]


def test_only_bound_actor_explicit_position_and_unchanged_approval(demo, field):
    call, motor = demo
    for req in ({"actor": "guest"}, {"thread": "other"}, {"node_id": 20}, {"text": "不要把办公室窗帘调到5%"}):
        with pytest.raises(PermissionError):
            call(request=req)
    with pytest.raises(PermissionError):
        call(goal=10)
    path = field[1]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(PermissionError):
        call()
    assert motor.sent == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows enrollment")
def test_installer_enrolls_curtain_independently_of_the_lamp(field, tmp_path, monkeypatch):
    from importlib.util import module_from_spec, spec_from_file_location

    import provision_office_lamp_credentials as credentials

    cfg, _ = field
    script = Path(__file__).resolve().parents[1] / "packaging/office-windows/office_site.py"
    spec = spec_from_file_location("curtain_installer", script)
    installer = module_from_spec(spec)
    spec.loader.exec_module(installer)
    checked = []
    monkeypatch.setattr(credentials, "require_private_paths", lambda paths: checked.extend(paths))
    (tmp_path / "status.key").write_bytes(b"s" * 40)
    target = dict(gateway_identity="synthetic", room_id=100, node_id=101, product_type=3)
    site_profile = dict(
        schema_version=1,
        actor="owner",
        thread="demo",
        expires_at=cfg["expires_at"],
        status_key_file="status.key",
        target=target,
        read_nodes=[dict(label="motor", room_id=100, node_id=10, product_type=6)],
    )
    profile = tmp_path / "site.json"
    profile.write_text(json.dumps(site_profile))
    assert set(installer.validated_configs(profile)) == {"status"}
    site_profile["curtain_control"] = {
        k: cfg[k] for k in ("owner_token_file", "model_key_file", "web_key_file")
    }
    profile.write_text(json.dumps(site_profile))
    turn = installer.validated_configs(profile)["turn"]
    assert (
        turn["port"] == 18770
        and "lamp_cli" not in turn
        and turn["curtain_policy_sha256"] == cfg["curtain_policy_sha256"]
    )
    assert field[1] in checked
    site_profile["curtain_control"]["web_score_key_file"] = "curtain-score.key"
    score_key = tmp_path / "curtain-score.key"
    score_key.write_bytes(b"fixture-only-score-credential-for-web")
    profile.write_text(json.dumps(site_profile))
    with pytest.raises(PermissionError, match="Web scoring identity"):
        installer.validated_configs(profile)
    grant = json.loads(field[1].read_bytes())
    grant["web_score_key_sha256"] = hashlib.sha256(score_key.read_bytes()).hexdigest()
    field[1].write_text(json.dumps(grant))
    turn = installer.validated_configs(profile)["turn"]
    assert turn["curtain_web_score_key_file"] == str(score_key)
    assert turn["curtain_room_label"] == "motor"
    site_profile["read_nodes"][0]["room_id"] = 200
    profile.write_text(json.dumps(site_profile))
    with pytest.raises(ValueError, match="differs"):
        installer.validated_configs(profile)


@pytest.mark.parametrize("case", ["offline", "uncalibrated", "moving", "wrong_model", "changed", "revoked"])
def test_held_moves_do_not_transmit(demo, case):
    call, motor = demo
    motor.online = case != "offline"
    motor.params.update(rs=int(case != "uncalibrated"), tp=25 if case == "moving" else 0)
    active = True

    def score(*args):
        nonlocal active
        if case == "changed":
            motor.params.update(cp=25, tp=25)
        active = case != "revoked"
        return dict(
            model_action="set_position",
            proposed_position=25 if case == "wrong_model" else 5,
            position_before=0,
            inference_ms=1,
        )

    if case == "revoked":
        with pytest.raises(PermissionError):
            call(score=score, active=lambda: active)
    else:
        assert call(score=score)["executed"] is False
    assert not motor.sent


@pytest.mark.parametrize(("web_scored", "room_score", "raw_request"), [
    (False, False, False), (True, False, False), (True, True, False),
    (False, False, True), (True, False, True),
])
def test_control_http_uses_bound_gateway_and_preserves_status_only_enrollment(
        field, tmp_path, monkeypatch, web_scored, room_score, raw_request):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    cfg, policy_file = field
    model_calls = []
    if web_scored:
        score_key = tmp_path / "web-score.key"
        score_key.write_bytes(b"synthetic-key-for-curtain-score-tests")
        cfg["curtain_web_score_key_file"] = str(score_key)
        policy = json.loads(policy_file.read_bytes())
        policy["web_score_key_sha256"] = hashlib.sha256(score_key.read_bytes()).hexdigest()
        policy_file.write_text(json.dumps(policy))
        cfg["curtain_policy_sha256"] = hashlib.sha256(policy_file.read_bytes()).hexdigest()

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer " + Path(cfg["model_key_file"]).read_text()
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model_calls.append(payload["messages"])
            advice = dict(
                mode="advice",
                model="home-decision-9b",
                executed=False,
                position_before=0,
                proposed_position=5,
                model_action="set_position",
                inference_ms=1,
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": json.dumps(advice)}}]}).encode())

    body = dict(actor="owner", thread="demo", message="http-turn", text="把办公室窗帘调到5%")
    if raw_request:
        body["text"] = "  帘子留百分之五的开度就好。"
    if room_score:
        cfg["curtain_room_label"] = "motor"
        body["text"] = "现在让办公室窗帘停在二十分之一的位置。"
    with (
        MockGateway() as gateway,
        ThreadingHTTPServer(("127.0.0.1", 0), Model) as model,
        ThreadingHTTPServer(("127.0.0.1", 0), site_lamp_turn.Handler) as service,
    ):
        cfg["model_origin"] = f"http://127.0.0.1:{model.server_port}"
        cfg["ledger"] = str(cfg["ledger"])
        policy_path = tmp_path / "turn.json"
        policy_path.write_text(json.dumps(cfg))
        service.config_path, service.stop_directory, service.environment = policy_path, None, "fixture"
        service.auth = b"Bearer " + Path(cfg["web_key_file"]).read_bytes()
        gateway.nodes = [dict(id=10, nt=2, pt=6, roomid=100, o=True, params=dict(cp=0, tp=0, rs=1))]
        original = gateway.respond
        sent = []

        def respond(query):
            if query["method"] == "gateway_set.prop":
                sent.append(query)
                assert query["nodes"] == [{"id": 10, "nt": 2, "set": {"tp": 5}}]
                gateway.nodes[0]["params"].update(cp=5, tp=5)
                return {"id": query["id"], "result": "ok"}
            return original(query)

        monkeypatch.setattr(gateway, "respond", respond)
        monkeypatch.setattr(site_lamp_status, "registered_gateway_reader", lambda cfg: gateway.reader())
        workers = [threading.Thread(target=httpd.serve_forever) for httpd in (service, model)]
        for worker in workers:
            worker.start()

        def post(auth):
            conn = http.client.HTTPConnection("127.0.0.1", service.server_port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/curtain-request" if raw_request else "/room-curtain-turn" if room_score else "/curtain-turn",
                    json.dumps(body),
                    {"Content-Type": "application/json", "Authorization": auth},
                )
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        try:
            assert post("Bearer test-query-only")[0] == 403
            policy_path.write_text(json.dumps({k: v for k, v in cfg.items() if k != "curtain_policy_sha256"}))
            assert post(service.auth.decode())[0] == 403
            assert not sent and not model_calls
            policy_path.write_text(json.dumps(cfg))
            if web_scored:
                from lamp_score_receipt import CURTAIN, ROOM_CURTAIN, curtain_context, sign
                assert post(service.auth.decode())[0] == 403
                context = curtain_context(body["actor"], body["thread"], body["message"], body["text"], cfg["curtain_policy_sha256"])
                advice = dict(mode="advice", model="home-decision-9b", position_before=0, proposed_position=5,
                              model_action="set_position", executed=False, inference_ms=12)
                domain = ROOM_CURTAIN if room_score else CURTAIN
                if room_score:
                    advice["target_label"] = "motor"
                    body["advice"] = sign(score_key, {**advice, "target_label": "other"}, context, domain)
                    assert post(service.auth.decode())[0] == 403
                body["advice"] = sign(score_key, advice, context)  # Wrong device domain.
                assert post(service.auth.decode())[0] == 403
                body["advice"] = sign(score_key, advice, context, domain)
                body["advice"]["proposed_position"] = 25
                assert post(service.auth.decode())[0] == 403
                body["advice"] = sign(score_key, advice, context, domain)
                body["message"] = "different-turn"
                assert post(service.auth.decode())[0] == 403
                other_turn = curtain_context(body["actor"], body["thread"], body["message"], body["text"], cfg["curtain_policy_sha256"])
                body["advice"] = sign(score_key, {**advice, "position_before": 25}, other_turn, domain)
                assert json.loads(post(service.auth.decode())[1])["status"] == "scoring_failed"
                body["message"] = "http-turn"
                body["advice"] = sign(score_key, advice, context, domain)
                assert not sent and not model_calls
            status, raw = post(service.auth.decode())
            assert status == 200
            receipt = json.loads(raw)
            assert receipt["gateway_ack"] and receipt["position_after"] == 5
            assert json.loads(post(service.auth.decode())[1]) == receipt
            assert len(sent) == 1
            if raw_request:
                body["text"] += "另一条"
                assert post(service.auth.decode())[0] == 403
                body["text"] = body["text"].removesuffix("另一条")
                assert len(sent) == 1
            if web_scored:
                assert not model_calls and receipt["model_ms"] == advice["inference_ms"]
            else:
                assert len(model_calls) == 1 and model_calls[0][1] == {"role": "user", "content": body["text"]}
                schema, frame = model_calls[0][0]["content"].split("\n", 1)
                assert schema == "residential.curtain.observation.v1" and json.loads(frame)["position"] == 0
        finally:
            for httpd in (service, model):
                httpd.shutdown()
            for worker in workers:
                worker.join()
