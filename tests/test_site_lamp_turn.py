import importlib.util
import http.client
import json
import sqlite3
import subprocess
import sys
import threading
import time
import zipfile
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ldm.home_mock import MockGateway

spec = importlib.util.spec_from_file_location(
    "site_lamp", Path(__file__).resolve().parents[1] / "scripts/site_lamp_turn.py"
)
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


def test_contact_capacity_only_attests_running_enrolled_writer(tmp_path, monkeypatch):
    from http.server import ThreadingHTTPServer
    from unittest.mock import Mock
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))
    import office_scene_plan as planner

    config = dict(actor="employee", thread="room", environment="fixture", expires_at=time.time() + 300,
                  channel_policy_sha256="a" * 64)
    path = tmp_path / "turn.json"
    path.write_text(json.dumps(config))
    with ThreadingHTTPServer(("127.0.0.1", 0), site.Handler) as server:
        server.config_path, server.enrollment, server.environment = path, config, "fixture"
        server.auth, server.stop_directory = b"Bearer fixture", tmp_path
        server.call_device = server.connect_node = Mock(side_effect=AssertionError("unexpected device access"))
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        policy = dict(config, host="127.0.0.1", port=server.server_port, service_key="fixture")
        try:
            planner.check_contact_writer(policy)
            for change in ({"actor": "other"}, {"service_key": "other"}, {"channel_policy_sha256": "b" * 64},
                           {"host": "unregistered.invalid"}, {"thread": "other"}):
                with pytest.raises(ValueError):
                    planner.check_contact_writer({**policy, **change})
            import site_channel_turn
            validated = Mock(return_value=dict(status="checked"))
            monkeypatch.setattr(site_channel_turn, "channel_turn", validated)
            for route in ("/channel-turn", "/bounded-channel-turn"):
                conn = http.client.HTTPConnection(*server.server_address, timeout=2)
                try:
                    conn.request("POST", route, "{}", {"Content-Type": "application/json", "Authorization": "Bearer fixture"})
                    response = conn.getresponse()
                    assert response.status == 200 and json.loads(response.read()) == {"status": "checked"}
                finally:
                    conn.close()
            assert validated.call_count == 2
            assert all(call.args[:2] == (config, {}) for call in validated.call_args_list)
            path.write_text(json.dumps({**config, "expires_at": time.time() - 10}))
            with pytest.raises(ValueError):
                planner.check_contact_writer(policy)
            server.call_device.assert_not_called()
        finally:
            server.shutdown()
            worker.join()


def test_purpose_relay_checks_enrollment_before_and_after_scoring(tmp_path, monkeypatch):
    from http.server import ThreadingHTTPServer
    from unittest.mock import Mock

    config = dict(actor="employee", thread="room", environment="fixture", expires_at=time.time() + 300)
    path = tmp_path / "site.json"
    path.write_text(json.dumps(config))
    scope = dict(actor="employee", thread="room", message="m1", text="  帮我解释一下怎么开灯  ")
    receipt = dict(mode="advice", model=site.MODEL, purpose="help", operation="help",
                   inference_ms=3, executed=False)
    scorer = Mock(return_value=receipt)
    monkeypatch.setattr(site, "model_decision", scorer)
    with ThreadingHTTPServer(("127.0.0.1", 0), site.Handler) as server:
        server.config_path, server.enrollment, server.environment = path, config, "fixture"
        server.auth, server.stop_directory = b"Bearer fixture", None
        server.call_device = Mock(side_effect=AssertionError("purpose must not access devices"))
        worker = threading.Thread(target=server.serve_forever)
        worker.start()

        def query(body, token="fixture"):
            conn = http.client.HTTPConnection(*server.server_address, timeout=4)
            try:
                conn.request("POST", "/request-purpose", json.dumps(body),
                             {"Content-Type": "application/json", "Authorization": "Bearer " + token})
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        try:
            assert query(scope, "unregistered")[0] == 403
            assert query({**scope, "actor": "different"})[0] == 403
            assert query({**scope, "text": " "})[0] == 400
            scorer.assert_not_called()
            status, data = query(scope)
            assert status == 200 and json.loads(data) == {"message": "m1", "advice": receipt}
            scorer.assert_called_once_with(config, scope["text"], "residential.request.purpose.v1", {})

            def revoke(*_):
                path.write_text(json.dumps({**config, "expires_at": time.time() - 1}))
                return receipt

            scorer.side_effect = revoke
            assert query(scope)[0] == 403
            assert query(scope)[0] == 403 and scorer.call_count == 2
            server.call_device.assert_not_called()
        finally:
            server.shutdown()
            worker.join()


def test_named_commands_reuse_the_bound_trial_and_never_select_a_different_lamp(tmp_path):
    from lamp_score_receipt import NAMED_LAMP, request_digest, sign
    from office_lamp_fixture import LampFixture

    key = tmp_path / "score.key"
    key.write_bytes(b"k" * 48)
    cfg = dict(actor="operator", thread="room", environment="fixture", grant="named-test", grant_mode="repeatable",
               target={"node_id": 101}, web_score_key_file=key, ledger=tmp_path / "turns.db", expires_at=time.time()+120)
    def request(turn, text, before, action):
        name = text[2:]
        return dict(actor="operator", thread="room", message=turn, text=text, advice=sign(key, dict(
            model="home-decision-9b", mode="advice", lamp_name=name, power_before=before,
            model_action=action, inference_ms=3, executed=False
        ), request_digest("operator", "room", turn, text), NAMED_LAMP))

    with MockGateway() as gateway:
        device = LampFixture(gateway)
        gateway.nodes[0]["params"]["p"] = False
        def read(cfg):
            assert cfg["read_nodes"] == [{"node_id": 101}]
            return {"lamps": [{"name":"走廊灯7", "bound":True, "online":True, "power":device.read()["p"]}]}
        def call(req):
            return site.named_lamp_turn(cfg, req, device, lambda: True, read)
        with pytest.raises(PermissionError):
            call(request("wrong", "打开走廊灯8", False, "turn_on"))
        opened = request("first", "打开走廊灯7", False, "turn_on")
        receipt = call(opened)
        assert receipt["status"] == "applied" and receipt["gateway_ack"] is True
        assert call(opened) == receipt and gateway.mock_commands_sent == 1
        closing = request("second", "关闭走廊灯7", True, "turn_off")
        with pytest.raises(PermissionError):
            call({**closing, "message":"tampered"})
        assert call(request("no-ref", "关闭走廊灯7", True, "turn_off"))["status"] == "restore_unmatched"
        closing["restore_for"] = receipt["restore_ref"]
        restored = call(closing)
        assert restored["status"] == "restored" and restored["power_after"] is False
        assert call(closing) == restored and gateway.mock_commands_sent == 2


@pytest.mark.parametrize("changed_after_preparation", [False, True])
def test_named_lamp_still_resolves_fresh_nodes_after_overlapping_discovery(tmp_path, monkeypatch, changed_after_preparation):
    import site_lamp_status
    from lamp_score_receipt import NAMED_LAMP, request_digest, sign
    from office_lamp_fixture import LampFixture

    key = tmp_path / "score.key"
    key.write_bytes(b"k" * 48)
    name, text = "走廊灯7", "打开走廊灯7"
    cfg = dict(actor="operator", thread="room", environment="fixture", grant="overlap", grant_mode="repeatable",
               target={"node_id": 101}, web_score_key_file=key, ledger=tmp_path / "turn.db", expires_at=time.time()+120)
    req = dict(actor="operator", thread="room", message="test-open", text=text)
    advice = dict(model="home-decision-9b", mode="advice", executed=False, inference_ms=2,
                  lamp_name=name, power_before=False, model_action="turn_on")
    req["advice"] = sign(key, advice, request_digest("operator", "room", "test-open", text), NAMED_LAMP)
    detected, prepared = threading.Event(), threading.Event()
    readers = []
    with MockGateway() as gateway:
        fixture = LampFixture(gateway)
        gateway.nodes[0]["params"]["p"] = False
        def discover(_config):
            detected.set()
            return gateway.reader()
        def named(_config, *, reader):
            readers.append(reader)
            after = reader is not None
            if after:
                assert prepared.is_set()
            return {"lamps": [dict(name=name, online=True, bound=True, power=after and changed_after_preparation)]}
        def device(config, *args):
            if args[0] == "prepare":
                assert detected.wait(3)
                prepared.set()
            return fixture(config, *args)
        monkeypatch.setattr(site_lamp_status, "registered_gateway_reader", discover)
        monkeypatch.setattr(site_lamp_status, "named_lamps", named)
        result = site.named_lamp_turn(cfg, req, device, lambda: True)
        assert [r is not None for r in readers] == [False, True]
        assert gateway.mock_commands_sent == (0 if changed_after_preparation else 1)
        assert result["status"] == ("pending_reconciliation" if changed_after_preparation else "applied")


@pytest.mark.parametrize("move_before_dispatch", [False, True])
def test_signed_turn_rechecks_monitored_target_before_native_dispatch(tmp_path, monkeypatch, move_before_dispatch):
    import site_lamp_status
    from ldm.yeelight_discovery import Gateway
    from lamp_score_receipt import NAMED_LAMP, request_digest, sign
    from office_lamp_fixture import LampFixture

    key = tmp_path / "score.key"
    key.write_bytes(b"k" * 48)
    gateway = Gateway("127.0.0.1", "mac", "did", "1")
    target = dict(node_id=101, room_id=201, product_type=3, gateway_identity=gateway.identity)
    config = dict(actor="employee", thread="room", environment="fixture", grant="named", grant_mode="repeatable",
                  target=target, web_score_key_file=key, ledger=tmp_path / "site.db", expires_at=time.time() + 60)
    monitor = site_lamp_status.RegisteredGatewayMonitor({**config, "gateway_identity": gateway.identity})
    monitor.first_scan.set()
    monitor.latest = time.monotonic(), gateway
    probes = []
    def verify(g, interface):
        probes.append(g)
        return True
    monkeypatch.setattr(site_lamp_status, "verify_gateway_address", verify)
    with MockGateway() as mock:
        fixture = LampFixture(mock)
        mock.nodes[0].update(roomid=201, n="走廊灯")
        monkeypatch.setattr(site_lamp_status, "YeelightReader", lambda host: mock.reader())
        def device(cfg, *args):
            receipt = fixture(cfg, *args)
            if move_before_dispatch and args[0] == "prepare":
                mock.nodes[0]["roomid"] = 202
            return receipt
        req = dict(actor="employee", thread="room", message="msg", text="打开走廊灯")
        advice = dict(model="home-decision-9b", mode="advice", executed=False, inference_ms=2,
                      lamp_name="走廊灯", power_before=False, model_action="turn_on")
        req["advice"] = sign(key, advice, request_digest("employee", "room", "msg", "打开走廊灯"), NAMED_LAMP)
        result = site.named_lamp_turn(config, req, device, lambda: True, read=monitor.read_named_lamps)
        assert probes == [gateway, gateway]
        assert mock.mock_commands_sent == (0 if move_before_dispatch else 1)
        assert result["status"] == ("pending_reconciliation" if move_before_dispatch else "applied")


def test_signed_target_controls_only_its_own_cycle(tmp_path):
    from lamp_score_receipt import NAMED_LAMP, lamp_context, sign
    from office_lamp_fixture import LampFixture

    key = tmp_path / "score.key"
    key.write_bytes(b"k" * 48)
    key_a, key_b = "a" * 64, "b" * 64
    names = {101: "主灯", 102: "灯甲", 103: "灯乙"}
    handles = {102: key_a, 103: key_b}
    config = dict(actor="operator", thread="room", environment="fixture", grant="cycle", grant_mode="repeatable",
                  target={"node_id": 101}, additional_lamps={h: {"node_id": i} for i, h in handles.items()},
                  web_score_key_file=key, lamp_cli=["local"], ledger=tmp_path / "turns.db", expires_at=time.time()+120)

    with MockGateway() as first, MockGateway() as second:
        devices = {102: LampFixture(first), 103: LampFixture(second)}
        for mock in (first, second):
            mock.nodes[0]["params"]["p"] = False

        def read(cfg):
            ident = cfg["node_id"]
            return {"lamps": [dict(name=names[ident], bound=True, online=True, power=devices[ident].read()["p"])]}

        def execute(local, *args):
            ident = local["target"]["node_id"]
            assert local["lamp_cli"] == ["local", "--target", handles[ident]]
            return devices[ident](local, *args)

        def request(ident, opening, message, restore=None):
            text = ("打开" if opening else "关闭") + names[ident]
            handle = handles[ident]
            advice = dict(model="home-decision-9b", mode="advice", lamp_name=names[ident], power_before=not opening,
                          model_action="turn_on" if opening else "turn_off", inference_ms=3, executed=False)
            return dict(actor="operator", thread="room", message=message, text=text, target_handle=handle,
                        restore_for=restore,
                        advice=sign(key, advice, lamp_context("operator", "room", message, text, handle), NAMED_LAMP))

        def send(body):
            return site.named_lamp_turn(config, body, execute, lambda: True, read)

        a, b = request(102, True, "a-on"), request(103, True, "b-on")
        with pytest.raises(PermissionError):
            send({**a, "target_handle": key_b})
        for body in (a, b):
            opened = send(body)
            assert opened["status"] == "applied" and opened["target_handle"] == body["target_handle"]
        assert send(a)["restore_ref"] == "a-on"
        assert send(request(102, False, "wrong", "b-on"))["status"] == "restore_unmatched"
        for ident, ref in ((102, "a-on"), (103, "b-on")):
            assert send(request(ident, False, ref + "-restore", ref))["status"] == "restored"
        assert first.mock_commands_sent == second.mock_commands_sent == 2
        assert all(device.read()["p"] is False for device in devices.values())


def test_fixture_power_survives_a_second_request_and_readback():
    fixture_spec = importlib.util.spec_from_file_location(
        "office_lamp_fixture", Path(__file__).resolve().parents[1] / "scripts/office_lamp_fixture.py"
    )
    module = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(module)
    with MockGateway() as gateway:
        cli = module.LampFixture(gateway)
        trial = cli({}, "prepare", "on")
        assert trial["restore_power"] == "off" and gateway.mock_commands_sent == 0
        assert cli({}, "apply", "--confirm", trial["trial_id"])["last_write_acknowledged"] is True
        next_read = cli({}, "prepare", "on")
        assert next_read["status"] == "no_change" and next_read["restore_power"] == "on"
        assert gateway.mock_commands_sent == 1


def test_web_scored_turn_checks_fresh_field_power_authority_and_replay(tmp_path, monkeypatch):
    from lamp_score_receipt import request_digest, sign

    fixture = importlib.util.spec_from_file_location("fixture", Path(site.__file__).with_name("office_lamp_fixture.py"))
    fixture_module = importlib.util.module_from_spec(fixture)
    fixture.loader.exec_module(fixture_module)
    key = tmp_path / "score.key"
    key.write_bytes(b"k" * 48)
    cfg = dict(actor="a", thread="t", environment="fixture", grant="single", web_score_key_file=key,
               ledger=tmp_path / "turns.db", expires_at=time.time() + 120)
    req = dict(actor="a", thread="t", message="m1", text="打开办公室演示灯")
    context = request_digest(*[req[k] for k in ("actor", "thread", "message", "text")])
    decision = dict(model="home-decision-9b", mode="advice", power_before=False, model_action="turn_on",
                    executed=False, inference_ms=3)
    signed = sign(key, decision, context)
    with MockGateway() as gateway:
        device = fixture_module.LampFixture(gateway)
        for invalid in (
            {**req, "advice": {**signed, "inference_ms": 9}},
            {**req, "message": "different", "advice": signed},
            {**req, "actor": "different", "advice": signed},
        ):
            with pytest.raises(PermissionError):
                site.scored_lamp_turn(cfg, invalid, device, lambda: True)
        with monkeypatch.context() as clock:
            clock.setattr(time, "time", lambda: signed["issued_at"] + 121)
            with pytest.raises(PermissionError):
                site.scored_lamp_turn(cfg, {**req, "advice": signed}, device, lambda: True)
        changed = sign(key, {**decision, "power_before": True, "model_action": "keep"}, context)
        held = site.scored_lamp_turn({**cfg, "grant": "changed"}, {**req, "advice": changed}, device, lambda: True)
        assert held["executed"] is False and gateway.mock_commands_sent == 0
        revoked = site.scored_lamp_turn({**cfg, "grant": "revoked"}, {**req, "advice": signed}, device, lambda: False)
        assert revoked["status"] == "approval_expired" and gateway.mock_commands_sent == 0
        turn = {**req, "advice": signed}
        applied = site.scored_lamp_turn(cfg, turn, device, lambda: True)
        assert applied["status"] == "applied" and applied["power_after"] is True
        assert site.scored_lamp_turn(cfg, turn, device, lambda: True) == applied
        assert gateway.mock_commands_sent == 1
        restored = site.run_turn(cfg, {**req, "message": "m2", "text": site.RESTORE_REQUEST}, device)
        assert restored["status"] == "restored" and restored["power_after"] is False
        assert gateway.mock_commands_sent == 2


@pytest.mark.parametrize(
    ("before", "action", "fail", "status", "writes"),
    [
        (False, "turn_on", False, "applied", 1),
        (True, "keep", False, "already_on", 0),
        (False, "keep", False, "action_held", 0),
        (True, "turn_on", False, "action_held", 0),
        (False, "turn_on", True, "pending_reconciliation", 1),
    ],
)
def test_single_approved_turn(tmp_path, before, action, fail, status, writes):
    cfg = dict(
        actor="5",
        thread="conversation",
        grant="single",
        expires_at=time.time() + 120,
        ledger=tmp_path / "ledger.sqlite",
        environment="fixture",
    )
    req = dict(actor="5", thread="conversation", message="m1", text="打开办公室演示灯")
    calls = []

    def device(_cfg, *args):
        calls.append(args[0])
        apply = args[0] == "apply"
        if apply and fail:
            raise TimeoutError
        return dict(
            trial_id="test",
            requested_power="on",
            restore_power="on" if before else "off",
            status="applied" if apply else ("no_change" if before else "prepared"),
            confirmation_expires_at_unix=time.time() + 40,
            write_attempts_upper_bound=int(apply),
            last_write_acknowledged=apply,
        )

    def score(_cfg, text, power):
        calls.append("score")
        assert power is before and text == req["text"]
        return dict(model_action=action, inference_ms=1)

    with pytest.raises(PermissionError):
        site.run_turn(cfg, {**req, "actor": "other"}, device, score)
    receipt = site.run_turn(cfg, req, device, score)
    assert receipt["status"] == status
    assert site.run_turn(cfg, req, device, score) == receipt
    with pytest.raises(PermissionError):
        site.run_turn(cfg, {**req, "message": "m2"}, device, score)
    assert calls == ["prepare", "score"] + ["apply"] * writes


@pytest.mark.parametrize("lost_receipt", [False, True])
def test_restore_original_trial_once_even_if_reply_is_lost(tmp_path, lost_receipt):
    module_spec = importlib.util.spec_from_file_location(
        "fixture", site.__file__.replace("site_lamp_turn.py", "office_lamp_fixture.py")
    )
    fixture = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(fixture)
    cfg = dict(
        actor="operator",
        thread="bound",
        grant="once",
        ledger=tmp_path / "turn.sqlite",
        expires_at=time.time() + 100,
        environment="fixture",
    )
    req = dict(actor="operator", thread="bound", message="one", text="打开办公室演示灯")
    restore = {**req, "message": "two", "text": site.RESTORE_REQUEST}
    with MockGateway() as gateway:
        lamp = fixture.LampFixture(gateway)
        before = lamp.read()

        def device(config, *args):
            result = lamp(config, *args)
            if args[0] == "restore" and lost_receipt:
                raise TimeoutError
            return result

        with pytest.raises(PermissionError):
            site.run_turn(cfg, restore, device)

        def score(*_):
            return {"model_action": "turn_on", "inference_ms": 1}

        assert site.run_turn(cfg, req, device, score)["status"] == "applied"
        with pytest.raises(PermissionError):
            site.run_turn(cfg, {**restore, "thread": "unbound"}, device)
        with pytest.raises(PermissionError):
            site.run_turn({**cfg, "expires_at": 0}, restore, device)
        receipt = site.run_turn(cfg, restore, device)
        assert receipt["status"] == ("pending_reconciliation" if lost_receipt else "restored")
        assert site.run_turn(cfg, {**restore, "message": "three"}, device) == receipt
        assert gateway.mock_commands_sent == 2
        assert lamp.read() == before


def test_repeatable_grant_keeps_cycles_and_duplicates_separate(tmp_path):
    fixture_spec = importlib.util.spec_from_file_location(
        "fixture", Path(site.__file__).with_name("office_lamp_fixture.py")
    )
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    cfg = dict(
        actor="demo",
        thread="bound",
        environment="fixture",
        ledger=tmp_path / "turn.sqlite",
        grant="registered",
        grant_mode="repeatable",
        expires_at=time.time() + 300,
    )
    with MockGateway() as gateway:
        lamp = fixture.LampFixture(gateway)
        entered = threading.Event()
        release = threading.Event()

        def score(*_):
            entered.set()
            assert release.wait(5)
            return {"model_action": "turn_on", "inference_ms": 1}

        def turn(message, original=None, config=cfg):
            body = {
                "actor": config["actor"],
                "thread": config["thread"],
                "message": message,
                "text": "打开办公室演示灯",
            }
            if original:
                body.update(text=site.RESTORE_REQUEST, restore_for=original)
            return site.run_turn(config, body, lamp, score)

        with ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(turn, "open-0")
            assert entered.wait(5)
            try:
                assert turn("open-0")["status"] == "pending_reconciliation"
                assert turn("racing")["status"] == "pending_reconciliation"
            finally:
                release.set()
            assert running.result()["restore_ref"] == "open-0"
        assert turn("another-open")["status"] == "restore_required"
        assert turn("restore-0", "open-0")["status"] == "restored"
        for i in range(1, 5):
            original = f"open-{i}"
            assert turn(original)["restore_ref"] == original
            assert turn("restore-0", "open-0")["status"] == "restored"  # historical receipt
            assert turn(f"stale-{i}", "open-0")["status"] == "restore_unmatched"
            assert lamp.read()["p"] is True
            assert turn(f"restore-{i}", original)["status"] == "restored"
            assert turn("another-open")["status"] == "restore_required"
        with pytest.raises(PermissionError):
            turn("restore-0", "open-4")
        with pytest.raises(PermissionError):
            turn("cross-scope", config={**cfg, "thread": "other"})
        with pytest.raises(PermissionError):
            turn("expired", config={**cfg, "expires_at": 0})
        assert gateway.mock_commands_sent == 10 and lamp.read()["p"] is False


def test_observed_state_without_ack_can_be_restored_and_replayed_without_resending(tmp_path):
    fixture_spec = importlib.util.spec_from_file_location(
        "fixture", Path(site.__file__).with_name("office_lamp_fixture.py")
    )
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    cfg = dict(actor="a", thread="t", environment="fixture", grant="g", grant_mode="repeatable",
               ledger=tmp_path / "turn.sqlite", expires_at=time.time() + 300)
    opening = dict(actor="a", thread="t", message="open", text="打开办公室演示灯")
    restore = {**opening, "message": "restore", "text": site.RESTORE_REQUEST, "restore_for": opening["message"]}
    with MockGateway() as gateway:
        lamp = fixture.LampFixture(gateway)

        def device(config, *args):
            receipt = lamp(config, *args)
            if args[0] in ("apply", "restore"):
                receipt["last_write_acknowledged"] = False
            return receipt

        def score(*_):
            return dict(model_action="turn_on", inference_ms=1)

        for request, table, status, expected_power in (
            (opening, "trials", "applied", True), (restore, "restorations", "restored", False)
        ):
            receipt = site.run_turn(cfg, request, device, score)
            assert receipt["status"] == status and receipt["gateway_ack"] is False
            assert receipt["power_after"] is expected_power and lamp.read()["p"] is expected_power
            assert receipt["executed"] is None
            if expected_power:
                assert receipt["restore_ref"] == opening["message"]
                another = site.run_turn(cfg, {**opening, "message": "open-again"}, device, score)
                assert another["status"] == "restore_required"
            # Replay a receipt generated before this reporting fix.
            with sqlite3.connect(cfg["ledger"]) as db:
                db.execute(f"UPDATE {table} SET receipt=?", (json.dumps({**receipt, "executed": True}),))
            assert site.run_turn(cfg, request, device, score) == receipt
        assert gateway.mock_commands_sent == 2


@pytest.mark.parametrize("raw,expected_code", [
    (b'{"error_code":"lamp_readback_mismatch","detail":"private test detail"}', "lamp_readback_mismatch"),
    (b'{"error_code":"private test detail"}', None),
    (b'not JSON', None),
])
def test_failed_prepare_records_local_diagnostic_and_never_resubmits(tmp_path, monkeypatch, raw, expected_code):
    owner = tmp_path / "owner.key"
    owner.write_bytes(b"fixture-owner")
    cfg = dict(actor="a", thread="t", environment="fixture", grant="g", grant_mode="repeatable",
               ledger=tmp_path / "turn.sqlite", expires_at=time.time() + 120,
               lamp_cli=["fixture-cli"], owner_token_file=str(owner))
    attempts = []
    def invoke(argv, **kwargs):
        attempts.append(argv[1:])
        return subprocess.CompletedProcess(argv, 1, raw, b"private test detail")
    monkeypatch.setattr(site.subprocess, "run", invoke)
    req = dict(actor="a", thread="t", message="open", text="打开办公室演示灯")
    first = site.run_turn(cfg, req)
    assert first["status"] == "observation_failed" and first["executed"] is False
    assert 0 <= first["prepare_ms"] <= first["site_ms"]
    assert site.run_turn(cfg, req) == first
    assert attempts == [["prepare", "on"]]
    assert "private test detail" not in json.dumps(first) and "field_code" not in first
    with sqlite3.connect(cfg["ledger"]) as db:
        assert db.execute("SELECT exception_type,exit_code,field_code FROM prepare_failures").fetchall() == [
            ("FieldProcessError", 1, expected_code)
        ]


@pytest.mark.parametrize("uncertain", ["apply", "restore"])
def test_manual_recovery_cli_receipt_retains_ack_without_replay(tmp_path, monkeypatch, uncertain):
    owner = tmp_path / "owner.key"
    owner.write_bytes(b"fixture-owner")
    cfg = dict(actor="a", thread="t", environment="fixture", grant="g", grant_mode="repeatable",
               ledger=tmp_path / "turn.sqlite", expires_at=time.time() + 120,
               lamp_cli=["fixture-cli"], owner_token_file=str(owner))
    operations = []

    def invoke(argv, **kwargs):
        action = argv[1]
        operations.append(action)
        status, count = {"prepare": ("prepared", 0), "apply": ("applied", 1), "restore": ("restored", 2)}[action]
        receipt = dict(status=status, trial_id="trial", requested_power="on", restore_power="off",
                       confirmation_expires_at_unix=time.time() + 60, write_attempts_upper_bound=count,
                       last_write_acknowledged=True)
        if action == uncertain:
            receipt.update(status="manual_recovery", last_error_code="lamp_readback_mismatch")
        return subprocess.CompletedProcess(argv, 2 if action == uncertain else 0, json.dumps(receipt).encode())

    monkeypatch.setattr(site.subprocess, "run", invoke)
    opening = dict(actor="a", thread="t", message="open", text="打开办公室演示灯")
    def score(*_):
        return {"model_action": "turn_on", "inference_ms": 1}
    req = opening
    receipt = site.run_turn(cfg, req, score=score)
    if uncertain == "restore":
        assert receipt["status"] == "applied"
        req = {**opening, "message": "close", "text": site.RESTORE_REQUEST, "restore_for": "open"}
        receipt = site.run_turn(cfg, req, score=score)
    assert receipt["status"] == "pending_reconciliation" and receipt["executed"] is None
    assert receipt["gateway_ack"] is True and receipt["readback_matched"] is False
    assert "power_after" not in receipt and "restore_ref" not in receipt
    assert site.run_turn(cfg, req, score=score) == receipt
    assert operations == (["prepare", "apply"] if uncertain == "apply" else ["prepare", "apply", "restore"])


@pytest.mark.parametrize("change", [{"trial_id": "other"}, {"write_attempts_upper_bound": True},
                                    {"write_attempts_upper_bound": 2}, {"last_write_acknowledged": 1},
                                    {"restore_power": "on"}, {"status": "applying"}])
def test_unmatched_manual_recovery_cannot_supply_gateway_ack(change):
    receipt = dict(trial_id="trial", requested_power="on", restore_power="off", status="manual_recovery",
                   write_attempts_upper_bound=1, last_write_acknowledged=True)
    with pytest.raises(ValueError):
        site.write_outcome({**receipt, **change}, "trial", opening=True)


def test_field_wrapper_records_real_return_values_without_issuing_extra_io(tmp_path):
    archive = tmp_path / "synthetic-field.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("ldm/__init__.py", "")
        package.writestr("ldm/lamp_control.py", '''
import json
from types import SimpleNamespace

def exchange(host, port, request, timeout):
    return {"result": "ok", "unrelated": "private"}

def _state(power, brightness):
    return SimpleNamespace(power=power, brightness=brightness, color_temperature=4000)

def main(args):
    _state(False, 100)
    exchange("loopback", 0, {"method": "gateway_get.node"}, 1)
    exchange("loopback", 0, {"method": "gateway_set.prop"}, 1)
    _state(True, 60)
    _state(True, 60)
    print(json.dumps(dict(trial_id=args[-1], status="manual_recovery", requested_power="on",
                          restore_power="off", write_attempts_upper_bound=1, last_write_acknowledged=True,
                          last_error_code="lamp_readback_mismatch")))
    return 2
''')
    owner = tmp_path / "owner.key"
    owner.write_bytes(b"test-owner")
    wrapper = Path(__file__).resolve().parents[1] / "packaging/office-windows/field_cli.py"
    cfg = dict(ledger=tmp_path / "operator.sqlite", owner_token_file=owner,
               lamp_cli=[sys.executable, "-I", str(wrapper), str(archive), sha256(archive.read_bytes()).hexdigest()])
    result = site.device(cfg, "apply", "--confirm", "specific-trial")
    assert result["status"] == "manual_recovery" and "samples" not in result
    with sqlite3.connect(cfg["ledger"]) as db:
        trial, action, raw = db.execute("SELECT trial,action,samples FROM field_readbacks").fetchone()
    assert (trial, action) == ("specific-trial", "apply") and "private" not in raw
    rows = json.loads(raw)
    assert [r['event'] for r in rows] == ['read', 'write_reply', 'read', 'read']
    assert rows[1]['ack'] is True and 0 <= rows[1]['exchange_ms'] <= rows[1]['elapsed_ms']
    assert all(r['at'].endswith('+00:00') for r in rows)
    assert [r['elapsed_ms'] for r in rows] == sorted(r['elapsed_ms'] for r in rows)
    assert [(r['power'],r['brightness_percent'],r['color_temperature_kelvin']) for r in rows if r['event']=='read'] == [
        (False, 100, 4000), (True, 60, 4000), (True, 60, 4000)]


def test_repeatable_grant_holds_after_ambiguous_write(tmp_path):
    cfg = dict(
        actor="a",
        thread="t",
        environment="fixture",
        ledger=tmp_path / "turn.sqlite",
        grant="g",
        grant_mode="repeatable",
        expires_at=time.time() + 300,
    )
    operations = []

    def device(_cfg, *args):
        operations.append(args[0])
        if args[0] == "apply":
            raise TimeoutError
        return dict(
            trial_id="original",
            requested_power="on",
            restore_power="off",
            status="prepared",
            write_attempts_upper_bound=0,
            confirmation_expires_at_unix=time.time() + 60,
        )

    def score(*_):
        return dict(model_action="turn_on", inference_ms=1)

    for message in ("one", "two", "one"):
        body = dict(actor="a", thread="t", text="打开办公室演示灯", message=message)
        assert site.run_turn(cfg, body, device, score)["status"] == "pending_reconciliation"
    assert operations == ["prepare", "apply"]


def test_same_native_manual_closure_releases_only_future_messages(tmp_path):
    cfg = dict(actor="a", thread="t", environment="fixture", ledger=tmp_path / "turn.sqlite",
               grant="g", grant_mode="repeatable", expires_at=time.time() + 300)
    req = dict(actor="a", thread="t", text="打开办公室演示灯", message="first")
    calls = []
    status = dict(trial_id="trial-one", requested_power="on", restore_power="off",
                  write_attempts_upper_bound=1, last_write_acknowledged=True)

    def device(cfg, action, *args):
        calls.append(action)
        if action == "prepare":
            return dict(status, status="prepared", write_attempts_upper_bound=0,
                        confirmation_expires_at_unix=time.time() + 60)
        assert action == "apply"
        return dict(status, status="manual_recovery", last_error_code="lamp_readback_mismatch")

    def run(message):
        return site.run_turn(cfg, {**req, "message": message}, device,
                             lambda *_: dict(model_action="turn_on", inference_ms=1))

    original = run("first")
    assert original["status"] == "pending_reconciliation"
    held = run("already-held")
    assert held["executed"] is False
    closed = dict(status, status="manual_closed")
    for change in ({"trial_id": "other"}, {"status": "manual_recovery"},
                   {"write_attempts_upper_bound": True}, {"last_write_acknowledged": False}):
        with pytest.raises(ValueError):
            site.reconcile_closed_open(cfg, lambda *_: {**closed, **change})

    def check(cfg, action):
        assert action == "status"
        return closed

    for _ in range(2):
        assert site.reconcile_closed_open(cfg, check)["device_commands_sent"] == 0
    assert run("first") == original and run("already-held") == held
    assert calls == ["prepare", "apply"]
    run("fresh")
    assert calls == ["prepare", "apply", "prepare", "apply"]


@pytest.mark.parametrize("restore_attempted", [False, True])
def test_manual_close_after_uncertain_restore_releases_only_new_open(tmp_path, restore_attempted):
    cfg = dict(actor="a", thread="t", environment="fixture", ledger=tmp_path / "turn.sqlite",
               grant="g", grant_mode="repeatable", expires_at=time.time() + 300)
    base = dict(trial_id="first-trial", requested_power="on", restore_power="off")
    closed = dict(base, status="manual_closed", write_attempts_upper_bound=1 + int(restore_attempted),
                  last_write_acknowledged=not restore_attempted)
    actions = []

    def device(_cfg, action, *args):
        actions.append(action)
        if action == "prepare":
            return dict(base, status="prepared", write_attempts_upper_bound=0,
                        confirmation_expires_at_unix=time.time() + 60)
        if action == "apply":
            return dict(base, status="applied", write_attempts_upper_bound=1, last_write_acknowledged=True)
        if action == "restore":
            if not restore_attempted:
                raise ValueError("No usable restore receipt")
            return dict(base, status="manual_recovery", write_attempts_upper_bound=2, last_write_acknowledged=False)
        assert action == "status"
        return closed

    def turn(message, restore=None):
        body = dict(actor="a", thread="t", message=message, text="打开办公室演示灯")
        if restore:
            body.update(text=site.RESTORE_REQUEST, restore_for=restore)
        return site.run_turn(cfg, body, device, lambda *_: dict(model_action="turn_on", inference_ms=1))

    opened = turn("first")
    assert opened["status"] == "applied"
    with pytest.raises(ValueError):
        site.reconcile_closed_open(cfg, device)
    pending = turn("undo", restore="first")
    assert pending["status"] == "pending_reconciliation" and pending["executed"] is None
    held = turn("before-close")
    assert held["status"] == "restore_required"
    for change in ({"status": "manual_recovery"}, {"trial_id": "unrelated"}, {"restore_power": "on"},
                   {"write_attempts_upper_bound": True}, {"write_attempts_upper_bound": 3},
                   {"last_write_acknowledged": None},
                   {"last_write_acknowledged": not closed["last_write_acknowledged"]}):
        with pytest.raises(ValueError):
            site.reconcile_closed_open(cfg, lambda *_: {**closed, **change})
    for _ in range(2):
        assert site.reconcile_closed_open(cfg, device)["device_commands_sent"] == 0
    assert turn("first") == opened and turn("undo", restore="first") == pending and turn("before-close") == held
    assert turn("extra-restore", restore="first")["status"] == "restore_unmatched"
    assert [a for a in actions if a != "status"] == ["prepare", "apply", "restore"]
    assert turn("new-open")["status"] == "applied"
    assert actions[-2:] == ["prepare", "apply"]


def test_expired_applied_lamp_requires_matching_independent_native_closure(tmp_path):
    cfg = dict(actor="a", thread="t", environment="fixture", ledger=tmp_path / "turn.sqlite",
               grant="g", grant_mode="repeatable", expires_at=time.time() + 600)
    req = dict(actor="a", thread="t", message="original", text="打开办公室演示灯")
    base = dict(trial_id="one", requested_power="on", restore_power="off",
                confirmation_expires_at_unix=time.time() + 60)
    native = {}
    operations = []
    at_baseline = False

    def device(_cfg, action, *args):
        operations.append(action)
        if action == "prepare":
            native.update(base, status="prepared", write_attempts_upper_bound=0)
        elif action == "apply":
            native.update(status="applied", write_attempts_upper_bound=1, last_write_acknowledged=True)
        elif action == "manual-close":
            assert args == ("--confirm", base["trial_id"])
            if not at_baseline:
                raise ValueError("Native reader still sees a different physical state")
            native["status"] = "manual_closed"
        else:
            assert action == "status"
        return native.copy()

    def run(message):
        return site.run_turn(cfg, {**req, "message": message}, device,
                             lambda *_: dict(model_action="turn_on", inference_ms=1))

    opened = run("original")
    assert opened["status"] == "applied"
    with pytest.raises(ValueError):
        site.reconcile_closed_open(cfg, device, close_expired=True)
    assert "manual-close" not in operations
    native["confirmation_expires_at_unix"] = time.time() - 1
    with pytest.raises(ValueError):
        site.reconcile_closed_open(cfg, device, close_expired=True)
    assert run("while-on")["status"] == "restore_required"
    at_baseline = True
    native["trial_id"] = "another"
    with pytest.raises(ValueError):
        site.reconcile_closed_open(cfg, device, close_expired=True)
    native["trial_id"] = base["trial_id"]
    for _ in range(2):
        assert site.reconcile_closed_open(cfg, device, close_expired=True)["device_commands_sent"] == 0
    assert operations.count("manual-close") == 2
    from site_field_process import NAMED_LAMP_RELEASE
    cfg["lamp_cli"] = ["python", "-B", "field_cli.py", "fixture.zip", NAMED_LAMP_RELEASE]
    def historical(_cfg, action, *args):
        if action == "status":
            return dict(native, trial_id="later", status="restored")
        assert (action, args) == ("historical-status", ("one",))
        return native.copy()

    native["trial_id"] = "different"
    with pytest.raises(ValueError):
        site.reconcile_closed_open(cfg, historical, close_expired=True)
    native["trial_id"] = "one"
    assert site.reconcile_closed_open(cfg, historical, close_expired=True)["device_commands_sent"] == 0
    assert run("original") == opened and run("while-on")["status"] == "restore_required"
    assert run("next")["status"] == "applied"
    assert operations.count("apply") == 2 and "restore" not in operations


def test_revocation_during_inference_suppresses_dispatch(tmp_path):
    cfg = dict(
        actor="demo",
        thread="bound",
        environment="fixture",
        grant="registered",
        grant_mode="repeatable",
        expires_at=time.time() + 120,
        ledger=tmp_path / "turn.sqlite",
    )
    active = True
    req = dict(actor="demo", thread="bound", message="open", text="打开办公室演示灯")

    def prepare(_cfg, action, *_args):
        assert action == "prepare"
        return dict(
            trial_id="t",
            requested_power="on",
            restore_power="off",
            status="prepared",
            write_attempts_upper_bound=0,
            confirmation_expires_at_unix=time.time() + 60,
        )

    def score(*_args):
        nonlocal active
        active = False
        return dict(model_action="turn_on", inference_ms=1)

    receipt = site.run_turn(cfg, req, prepare, score, still_enrolled=lambda: active)
    assert receipt["executed"] is False and receipt["status"] == "approval_expired"

@pytest.mark.parametrize("reason", ["operator_revoked", "field_confirmation_expired"])
def test_long_lived_registration_rechecks_both_authorities(tmp_path, reason):
    proof = tmp_path / "issued"
    digest = sha256(b'synthetic registration').hexdigest()
    proof.write_text(digest)
    cfg = dict(actor="a", thread="t", environment="fixture", grant="g", grant_mode="repeatable",
               ledger=tmp_path / "ledger", expires_at=None, grant_lifetime="until_revoked",
               approval_file=str(proof), approval_digest=digest)
    assert site.approval_active(cfg)
    calls = []
    def device(cfg, action, *_):
        calls.append(action)
        return dict(trial_id="trial", status="prepared", requested_power="on", restore_power="off",
                    write_attempts_upper_bound=0, confirmation_expires_at_unix=time.time() +
                    (-2 if reason == "field_confirmation_expired" else 60))
    def score(*_):
        if reason == "operator_revoked":
            proof.unlink()
        return dict(model_action="turn_on", inference_ms=1)
    result = site.run_turn(cfg, dict(actor="a", thread="t", text="打开办公室演示灯", message="one"), device, score)
    assert result["executed"] is False and result["status"] == "approval_expired"
    assert calls == ["prepare"]


def test_legacy_field_scores_employee_words_against_independently_prepared_power(tmp_path):
    from unittest.mock import Mock
    cfg = dict(actor="u", thread="t", grant="g", ledger=tmp_path / "ledger.sqlite",
               expires_at=time.time()+100, environment="fixture")
    req = dict(actor="u", thread="t", message="m", text="打开办公室演示灯", employee_text="  劳驾把展示灯点亮吧。  ")
    device = Mock(return_value={"status": "prepared", "restore_power": "off", "requested_power": "on",
                                "trial_id": "test-trial", "write_attempts_upper_bound": 0,
                                "confirmation_expires_at_unix": time.time()+60})
    score = Mock(return_value={"model_action": "keep", "inference_ms": 23})
    result = site.run_turn(cfg, req, device, score)
    assert result["status"] == "action_held" and result["executed"] is False
    score.assert_called_once_with(cfg, req["employee_text"], False)
    device.assert_called_once_with(cfg, "prepare", "on")
