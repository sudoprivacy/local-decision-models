"""Use a gated synthetic field process to observe the real signed HTTP and pipe boundaries."""
import http.client
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))
from lamp_score_receipt import NAMED_LAMP, lamp_context, sign
from site_field_process import NAMED_LAMP_RELEASE, NativeFieldProcess
from site_lamp_turn import Handler, PowerIdentity, device

PROCESS = """
import json, sys, time
from pathlib import Path
root = Path(__file__).parent
probe = None
for line in sys.stdin:
    frame = json.loads(line)
    if set(frame) in ({"prepare_gateway"}, {"prepare_gateway", "alongside_names"}):
        if "alongside_names" in frame:
            assert frame["alongside_names"] == probe and frame["prepare_gateway"] != probe
            (root / "second").touch()
        probe = frame["prepare_gateway"]
        (root / "probe").touch()
        print(json.dumps([0, probe, ""]), flush=True)
        continue
    if (root / "mode").read_text() == "probe":
        assert frame["gateway_probe"] == probe and probe
    assert frame['token'] == 'fixture-secret'
    assert frame['args'][:3] == ['set-power', 'off', 'on']
    with (root/'writes').open('a') as log:
        log.write('1')
    mode = (root/'mode').read_text()
    if 'observe_power' in frame and mode != 'old':
        ack = {'power_ack': 'wrong' if mode == 'wrong' else frame['observe_power']}
        print(json.dumps(ack), flush=True)
        if mode == 'duplicate':
            print(json.dumps(ack), flush=True)
        if mode == 'lost':
            sys.exit(1)
        if mode == 'gated':
            until = time.monotonic() + 10
            while not (root/'release').exists() and time.monotonic() < until:
                time.sleep(.01)
    result = dict(status='applied', write_attempts_upper_bound=1, last_write_acknowledged=True,
                  requested_power='on', restore_power='off', trial_id='a'*32)
    print(json.dumps([0, json.dumps(result), '']), flush=True)
"""


@contextmanager
def bridge(root, mode, *, monitor=None):
    cli = root / "fixture.py"
    cli.write_text(PROCESS)
    (root / "mode").write_text(mode)
    (root / "owner").write_text("fixture-secret")
    key = root / "score"
    key.write_bytes(b"fixture-signing" * 4)
    prefix = [sys.executable, "-B", str(cli), "fixture", NAMED_LAMP_RELEASE]
    environment = "office" if mode == "probe" else "fixture"
    config = dict(environment=environment, grant_mode="repeatable", expires_at=time.time() + 180,
                  actor="employee", thread="one", lamp_cli=prefix, target={}, grant="lamp",
                  web_score_key_file=str(key), owner_token_file=str(root / "owner"))
    if monitor is not None:
        config["target"] = {"gateway_identity": "bound"}
    path = root / "turn.json"
    path.write_text(json.dumps(config))
    with NativeFieldProcess(prefix, path) as worker, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.config_path, server.enrollment, server.environment = path, config, environment
        server.auth, server.stop_directory = b"Bearer fixture", None
        server.field_worker = worker
        if monitor is not None:
            server.power_identity = PowerIdentity(worker, monitor, path, config)
            raw = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
            server.power_identity.setting.write_bytes(b"udp-v1 " + sha256(raw).hexdigest().encode())
        server.call_device = partial(device, run_command=worker.run_command)
        server.read_named_lamps = lambda _: {"lamps": [dict(name="筒灯", online=True, bound=True)]}
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .03})
        thread.start()
        conn = http.client.HTTPConnection(*server.server_address, timeout=4)
        try:
            def send(opt_in=True, tamper=False):
                req = dict(actor="employee", thread="one", message="m1", text="开筒灯")
                advice = dict(mode="advice", model="home-decision-9b", executed=False, lamp_name="筒灯",
                              power_before=False, model_action="turn_on", inference_ms=11)
                req["advice"] = sign(key, advice, lamp_context("employee", "one", "m1", req["text"]), NAMED_LAMP)
                if tamper:
                    req["text"] += "！"
                headers = {"Authorization": "Bearer fixture", "Content-Type": "application/json"}
                if opt_in:
                    headers["X-Office-Observe-Power"] = "1"
                conn.request("POST", "/absolute-lamp-turn", json.dumps(req), headers)
                return conn.getresponse()
            def hint(auth="Bearer fixture", **fields):
                data = dict(actor="employee", thread="one", message="m1")
                data.update(fields)
                with closing(http.client.HTTPConnection(*server.server_address, timeout=4)) as client:
                    client.request("POST", "/prepare-lamp-identity", json.dumps(data),
                                   {"Authorization": auth, "Content-Type": "application/json"})
                    with client.getresponse() as response:
                        return response.status, response.read()

            send.hint = hint
            yield send
        finally:
            (root / "release").touch()
            conn.close()
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("alongside", [False, True])
def test_hint_never_contains_or_authorizes_an_operation(tmp_path, monkeypatch, alongside):
    monitor = Mock(config={"gateway_identity": "bound"})
    live_names = Mock(return_value={"lamps": [dict(name="筒灯", online=True, bound=True)]})
    monkeypatch.setattr("site_lamp_status.named_lamps", live_names)
    with bridge(tmp_path, "probe", monitor=monitor) as send:
        if alongside:
            path = tmp_path / "lamp-identity.txt"
            path.write_bytes(path.read_bytes().replace(b"udp-v1 ", b"udp-names-v1 "))
        for invalid in (dict(auth="no"), dict(thread="other"), dict(actor="other"), dict(message=""),
                        dict(message="cron:01"), dict(advice={}), dict(target_handle="private")):
            assert send.hint(**invalid)[0] == 403
        monitor.prepare_power_reader.assert_not_called()
        assert not (tmp_path / "probe").exists()
        code, raw = send.hint()
        assert code == 200 and json.loads(raw) == {"device_commands_sent": 0}
        monitor.prepare_power_reader.assert_called_once()
        assert (tmp_path / "probe").exists()
        with send(tamper=True) as response:
            assert response.status == 403
        monitor.consume_power_reader.assert_not_called()
        live_names.assert_not_called()
        assert not (tmp_path / "second").exists()
        assert not (tmp_path / "writes").exists()
        with send() as response:
            assert response.status == 200 and response.getheader("X-Office-Power-Ack") == "1"
            assert json.loads(response.read())["executed"] is True
        assert (tmp_path / "writes").read_text() == "1"
        assert (tmp_path / "second").exists() is alongside
        monitor.consume_power_reader.assert_called_once_with(monitor.prepare_power_reader.return_value)
        live_names.assert_called_once_with({"gateway_identity": "bound", "interface": None,
                                            "read_nodes": [{"gateway_identity": "bound"}]},
                                           reader=monitor.consume_power_reader.return_value)


def test_disabled_hint_and_changed_enrollment_do_no_work(tmp_path):
    monitor = Mock(config={"gateway_identity": "bound"})
    with bridge(tmp_path, "probe", monitor=monitor) as send:
        setting = tmp_path / "lamp-identity.txt"
        setting.write_bytes(b"udp-v1 " + b"1" * 64)
        send.hint()
        setting.unlink()
        send.hint()
        path = tmp_path / "turn.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "grant": "changed"}))
        assert send.hint()[0] == 403
        path.write_text("{}")
        assert send.hint()[0] == 400
        assert not (tmp_path / "probe").exists() and not (tmp_path / "writes").exists()
        monitor.prepare_power_reader.assert_not_called()


@pytest.mark.parametrize("reason", ["message", "expired", "binding", "revoked", "interface", "disabled", "busy"])
def test_mismatched_identity_is_never_consumed(reason, tmp_path, monkeypatch):
    monitor = Mock(config=dict(gateway_identity="bound"))
    worker = Mock()
    worker.probe_while_reading.return_value = (object(), None if reason == "busy" else "marker")
    slot = PowerIdentity(worker, monitor, tmp_path / "turn.json", {"grant": "this"})
    slot.setting.write_bytes(slot.expected)
    clock = Mock(return_value=1)
    monkeypatch.setattr("site_lamp_turn.time", SimpleNamespace(monotonic=clock))
    assert slot.prepare("m", lambda: True) is (reason != "busy")
    assert not slot.prepare("repeat", lambda: True)
    target = dict(gateway_identity="other" if reason == "binding" else "bound")
    if reason == "expired":
        clock.return_value += .251
    if reason == "disabled":
        slot.setting.unlink()
    if reason == "interface":
        target["interface"] = "changed"
    if reason == "revoked":
        with pytest.raises(PermissionError):
            slot.consume("m", target, lambda: False)
    else:
        assert slot.consume("other" if reason == "message" else "m", target, lambda: True) is None
    monitor.consume_power_reader.assert_not_called()
    worker.run_command.assert_not_called()


def test_inflight_identity_is_single_use_and_late_results_cannot_keep_it_alive(tmp_path, monkeypatch):
    monitor = Mock(config=dict(gateway_identity="bound"))
    prepared, release = threading.Event(), threading.Event()
    clock = Mock(return_value=1)
    monkeypatch.setattr("site_lamp_turn.time", SimpleNamespace(monotonic=clock))

    def probe(read, target, *, require_marker):
        assert require_marker is True
        data = read(target)
        prepared.set()
        assert release.wait(3)
        return data, "marker"

    worker = Mock()
    worker.probe_while_reading.side_effect = probe
    slot = PowerIdentity(worker, monitor, tmp_path / "turn.json", {"grant": "this"})
    slot.setting.write_bytes(slot.expected)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(slot.prepare, "m", lambda: True)
        try:
            assert prepared.wait(3)
            assert not slot.prepare("overlap", lambda: True)
            clock.return_value += .251
        finally:
            release.set()
        assert not pending.result(timeout=3)
    target = dict(gateway_identity="bound")
    assert slot.consume("m", target, lambda: True) is None
    assert slot.prepare("next", lambda: True)
    read = Mock(return_value={"lamps": []})
    monkeypatch.setattr("site_lamp_status.named_lamps", read)
    assert slot.consume("next", target, lambda: True) == ({"lamps": []}, "marker")
    assert slot.consume("next", target, lambda: True) is None
    read.assert_called_once()
    worker.run_command.assert_not_called()


@pytest.mark.parametrize("observe", [True, False])
def test_signed_office_request_only_probes_after_authentication(tmp_path, observe):
    with bridge(tmp_path, "probe") as send, send(observe, tamper=True) as response:
        assert response.status == 403
        assert not (tmp_path / "probe").exists() and not (tmp_path / "writes").exists()
    with bridge(tmp_path, "probe") as send, send(observe) as response:
        assert response.status == 200 and (tmp_path / "probe").exists()
        assert response.getheader("X-Office-Power-Ack") == ("1" if observe else None)
        assert json.loads(response.read())["executed"] is True
        assert (tmp_path / "writes").read_text() == "1"


def test_headers_arrive_while_readback_blocked(tmp_path):
    with bridge(tmp_path, "gated") as send:
        with send(tamper=True) as error:
            assert error.status == 403 and error.getheader("X-Office-Power-Ack") is None
            assert not (tmp_path / "writes").exists()
        with send() as response:
            assert response.status == 200 and response.getheader("X-Office-Power-Ack") == "1"
            assert response.will_close and response.getheader("Content-Length") is None
            (tmp_path / "release").touch()
            receipt = json.loads(response.read(4097))
            assert receipt["executed"] is True and receipt["status"] == "power_observed"
            assert (tmp_path / "writes").read_text() == "1"


@pytest.mark.parametrize("mode,opt_in", [("old", True), ("gated", False)])
def test_receipt_compatible_without_progress(tmp_path, mode, opt_in):
    with bridge(tmp_path, mode) as send, send(opt_in) as response:
        assert response.status == 200 and response.getheader("X-Office-Power-Ack") is None
        assert response.getheader("Content-Length") is not None
        assert json.loads(response.read())["power_after"] is True
        assert (tmp_path / "writes").read_text() == "1"


@pytest.mark.parametrize("mode", ["lost", "duplicate", "wrong"])
def test_partial_or_wrong_ack_is_not_a_completed_write(tmp_path, mode):
    with bridge(tmp_path, mode) as send, send() as response:
        assert response.status == 200
        assert response.getheader("X-Office-Power-Ack") == (None if mode == "wrong" else "1")
        receipt = json.loads(response.read(4097))
        assert receipt["executed"] is None and receipt["status"] == "pending_reconciliation"
        assert (tmp_path / "writes").read_text() == "1"


@pytest.mark.parametrize("state", ["busy", "unstarted", "exited", "unsupported"])
def test_identity_without_a_pipe_cannot_start_an_unusable_lan_probe(tmp_path, state):
    from site_field_process import SINGLE_LAMP_RELEASE

    monitor = Mock(config={"gateway_identity": "bound"})
    worker = NativeFieldProcess([SINGLE_LAMP_RELEASE if state == "unsupported" else NAMED_LAMP_RELEASE],
                                tmp_path / "turn.json")
    if state != "unstarted":
        worker.process = Mock()
        worker.process.poll.return_value = 0 if state == "exited" else None
    identity = PowerIdentity(worker, monitor, tmp_path / "turn.json", {"grant": "this"})
    identity.setting.write_bytes(identity.joint)
    if state == "busy":
        worker.lock.acquire()
    try:
        assert identity.prepare("m", lambda: True) is False
        assert identity.claim("m", {"gateway_identity": "bound"}, lambda: True) is None
        monitor.prepare_power_reader.assert_not_called()
        monitor.consume_power_reader.assert_not_called()
        # The same failure must not suppress ordinary name resolution.
        called = Mock(return_value="name")
        assert worker.probe_while_reading(called, "target") == ("name", None)
        called.assert_called_once_with("target")
    finally:
        if state == "busy":
            worker.lock.release()
        worker.io.shutdown(wait=True)
