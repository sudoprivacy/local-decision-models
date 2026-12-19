"""Use a gated synthetic field process to observe the real signed HTTP and pipe boundaries."""
import http.client
import json
import sys
import threading
import time
from contextlib import contextmanager
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))
from lamp_score_receipt import NAMED_LAMP, lamp_context, sign
from site_field_process import NAMED_LAMP_RELEASE, NativeFieldProcess
from site_lamp_turn import Handler, device

PROCESS = """
import json, sys, time
from pathlib import Path
root = Path(__file__).parent
probe = None
for line in sys.stdin:
    frame = json.loads(line)
    if set(frame) == {"prepare_gateway"}:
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
def bridge(root, mode):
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
    path = root / "turn.json"
    path.write_text(json.dumps(config))
    with NativeFieldProcess(prefix, path) as worker, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.config_path, server.enrollment, server.environment = path, config, environment
        server.auth, server.stop_directory = b"Bearer fixture", None
        server.field_worker = worker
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
            yield send
        finally:
            (root / "release").touch()
            conn.close()
            server.shutdown()
            thread.join()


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
