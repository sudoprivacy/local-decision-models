"""Exercise the two authenticated HTTP requests with the real monitor and no hardware."""

import http.client
import importlib.util
import json
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm.yeelight_discovery import Gateway

spec = importlib.util.spec_from_file_location(
    "site_lamp_status", Path(__file__).resolve().parents[1] / "scripts/site_lamp_status.py"
)
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


@contextmanager
def reader_session(monkeypatch):
    gateway = Gateway("127.0.0.1", "mock-mac", "mock-did", "mock-pid")
    config = dict(actor="actor", thread="thread", expires_at=time.time() + 60,
                  read_nodes=[{"label": "fixture"}], gateway_identity=gateway.identity)
    monitor = site.RegisteredGatewayMonitor(config)
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway, None)
    calls = []
    interfaces = ["lan"]
    state = [False]

    def verify(*args, **kwargs):
        calls.append("probe")
        return True

    def observe(current, source, *, include_backlight, reader, durations):
        assert current is config and source is monitor and include_backlight
        assert reader.host == gateway.host
        assert durations == {}
        durations.update(node=2.5, topology=5.25)
        calls.append("read")
        return {"at_read": state[0]}

    monkeypatch.setattr(monitor, "monitored_interfaces", lambda: tuple(interfaces))
    monkeypatch.setattr(site, "verify_gateway_address", verify)
    monkeypatch.setattr(site, "model_room_observation", observe)
    with site.ThreadingHTTPServer(("127.0.0.1", 0), site.Handler) as server:
        server.gateway_monitor = monitor
        server.config = config
        server.auth = b"Bearer test"
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            with closing(http.client.HTTPConnection(*server.server_address, timeout=3)) as conn:
                yield SimpleNamespace(conn=conn, config=config, server=server, monitor=monitor,
                                      calls=calls, interfaces=interfaces, state=state)
        finally:
            server.shutdown()
            thread.join(2)


def post(conn, path="/room-property-observation", *, key="Bearer test", nonce="e" * 32, headers=None, **change):
    data = {"actor": "actor", "thread": "thread", "request_id": nonce, **change}
    conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json", "Authorization": key})
    with conn.getresponse() as response:
        body = response.read()
        if headers is not None:
            headers.update(response.getheaders())
        if response.status == 204:
            assert not body and not response.will_close and response.getheader("X-Room-Request") == nonce
        else:
            assert response.will_close
        return response.status, json.loads(body) if response.status == 200 else None


PREPARE = "/prepare-room-identity"


def test_prepared_connection_reports_timings_only_when_consumed(monkeypatch):
    with reader_session(monkeypatch) as r:
        headers = {}
        assert post(r.conn, PREPARE, headers=headers) == (204, None)
        assert "X-Office-Read-Timing" not in headers
        assert "Server-Timing" not in headers
        assert r.calls == ["probe"]
        r.state[0] = True
        assert post(r.conn, headers=headers) == (200, {"request_id": "e" * 32, "at_read": True})
        assert headers["X-Office-Read-Timing"] == "node;dur=2.50, topology;dur=5.25"
        assert "observe;dur=" in headers["Server-Timing"]
        assert r.calls == ["probe", "read"]


def test_preparation_never_reads_state_and_cannot_cross_connections(monkeypatch):
    with reader_session(monkeypatch) as r:
        assert post(r.conn, PREPARE)[0] == 204
        assert r.calls == ["probe"]
        with closing(http.client.HTTPConnection(*r.server.server_address, timeout=3)) as other:
            assert post(other)[1]["at_read"] is False
        assert r.calls == ["probe", "probe", "read"]
        r.state[0] = True
        assert post(r.conn) == (200, {"request_id": "e" * 32, "at_read": True})
        assert r.calls == ["probe", "probe", "read", "read"]
        assert post(r.conn)[0] == 200
        assert r.calls[-2:] == ["probe", "read"]


@pytest.mark.parametrize("case", ["auth", "actor", "thread", "nonce", "shape", "read_scope", "expired", "missing"])
def test_bad_preparation_does_not_probe(monkeypatch, case):
    with reader_session(monkeypatch) as r:
        params = dict(auth={"key": "wrong"}, actor={"actor": "other"}, thread={"thread": "other"},
                      nonce={"nonce": "short"}, shape={"unexpected": True}).get(case, {})
        if case == "expired":
            r.config["expires_at"] = 0
        if case == "read_scope":
            r.config["read_nodes"] = []
        if case == "missing":
            r.server.gateway_monitor = None
        assert post(r.conn, PREPARE, **params)[0] in {400, 403, 404}
        assert not r.calls


@pytest.mark.parametrize("case", [
    "expired", "credential", "nonce", "actor", "thread", "binding", "repeat", "other_path", "monitor",
    "moved", "offline", "interface", "stale", "deny_second_probe",
])
def test_revalidate_every_consumer_or_discard(monkeypatch, case):
    with reader_session(monkeypatch) as r:
        assert post(r.conn, PREPARE)[0] == 204
        params = dict(credential={"key": "wrong"}, actor={"actor": "other"}, thread={"thread": "other"},
                      nonce={"nonce": "d" * 32}, repeat={"path": PREPARE}, other_path={"path": "/lamp-status"})
        if case == "expired":
            r.config["expires_at"] = 0
        if case == "binding":
            r.config["read_nodes"][0]["label"] = "other"
        if case == "monitor":
            r.server.gateway_monitor = None
        if case == "interface":
            r.interfaces.append("wifi")
        if case == "offline":
            r.monitor.latest = None
        if case == "moved":
            r.monitor.latest = (time.monotonic(), Gateway("127.0.0.2", "m", "d", "p"), None)
        if case == "stale":
            r.monitor.latest = (time.monotonic() - 5, *r.monitor.latest[1:])
        if case == "deny_second_probe":
            r.monitor.latest = (time.monotonic(), *r.monitor.latest[1:])
            def deny(*args, **kwargs):
                raise ValueError("identity changed")
            monkeypatch.setattr(site, "verify_gateway_address", deny)
        assert post(r.conn, **params.get(case, {}))[0] in {403, 503}
        assert r.calls == ["probe"]


@pytest.mark.parametrize("case", ["new_scan", "late", "rediscovery"])
def test_ordinary_verification_on_slow_or_superseded_preparation(monkeypatch, case):
    with reader_session(monkeypatch) as r:
        now = time.monotonic()
        clock = [now]
        monkeypatch.setattr(site, "time", SimpleNamespace(perf_counter=time.perf_counter, monotonic=lambda: clock[0]))
        if case == "rediscovery":
            def recover(*args, **kwargs):
                r.calls.append("probe")
                return len(r.calls) > 1
            monkeypatch.setattr(site, "verify_gateway_address", recover)
            monkeypatch.setattr(site, "registered_gateway_reader", lambda _: site.YeelightReader("127.0.0.1"))
        assert post(r.conn, PREPARE)[0] == 204
        if case == "new_scan":
            r.monitor.latest = (now, *r.monitor.latest[1:])
        if case == "late":
            clock[0] += .251
        assert post(r.conn)[0] == 200
        assert r.calls == ["probe", "probe", "read"]


@pytest.mark.parametrize("denied", [True, False])
def test_prepare_one_directed_window_then_use_ordinary_reader_only_on_demand(monkeypatch, denied):
    # Exercise the original address implementation with a controlled socket round.
    real_verify = site.verify_gateway_address
    with reader_session(monkeypatch) as r:
        from ipaddress import IPv4Network
        lan = SimpleNamespace(network=IPv4Network("127.0.0.0/24"))
        monkeypatch.setattr(site, "lan_interfaces", lambda _: [lan])
        r.monitor.retry_status_probe = True
        r.monitor.repeat_status_probe = True
        probes = []

        def attempt(gateway, network, offsets, **kwargs):
            probes.append(offsets)
            assert network is lan
            if denied:
                raise ValueError("conflict")
            return len(probes) == 2

        monkeypatch.setattr(site, "verify_gateway_address", real_verify)
        monkeypatch.setattr(site, "_address_rounds", attempt)
        monkeypatch.setattr(site, "registered_gateway_reader", lambda _: pytest.fail("unexpected full scan"))
        code, _ = post(r.conn, PREPARE)
        assert probes == [(.15,)] and not r.calls
        if denied:
            assert code == 503
        else:
            assert code == 204
            assert post(r.conn)[0] == 200
            assert probes == [(.15,), (.15, .225, .3)] and r.calls == ["read"]


def test_disconnect_during_preparation_never_starts_a_room_read(monkeypatch):
    with reader_session(monkeypatch) as r:
        assert post(r.conn, PREPARE)[0] == 204
        r.conn.close()
        assert r.calls == ["probe"]
        assert post(r.conn)[0] == 200
        assert r.calls == ["probe", "probe", "read"]
