"""Use real local sockets to test interruptions on the read-only employee room route."""

import http.client
import json
import socketserver
import threading
import time
from collections import Counter
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest
import site_lamp_status as site

from ldm.yeelight import YeelightReader
from ldm.yeelight_discovery import Gateway


@contextmanager
def room_server(faults, *, refresh="same", parallel=False):
    calls = Counter()
    lock = threading.Lock()
    release = threading.Event()

    class InventoryHandler(socketserver.StreamRequestHandler):
        def handle(self):
            packet = json.loads(self.rfile.readline())
            name = packet["method"]
            assert name in ("gateway_get.node", "gateway_get.topology")
            typ = name.split(".")[1]
            with lock:
                calls[typ] += 1
                attempt = calls[typ]
            fault = faults.get((typ, attempt))
            if fault == "closed":
                return
            if fault == "silent":
                release.wait(3)
                return
            if fault == "invalid":
                self.wfile.write(b"invalid-json\r\n")
                return
            reply = {"id": packet["id"]}
            if fault == "denied":
                reply["error"] = "access_denied"
            elif typ == "topology":
                reply.update(method="gateway_post.topology", nodes=[
                    {"nt": 2, "roomid": 77 if fault == "moved" else 9, "id": 1, "n": f"Room{attempt}"}
                ])
            else:
                reply.update(nodes=[{"nt": 2, "pt": 3, "id": 1, "n": f"Room{attempt}",
                                     "o": True, "params": {"p": attempt > 1}}])
            self.wfile.write(json.dumps(reply).encode() + b"\r\n")

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), InventoryHandler) as wire, site.ThreadingHTTPServer(
        ("127.0.0.1", 0), site.Handler
    ) as server:
        config = dict(actor="u", thread="t", node_id=1, expires_at=time.time() + 60,
                      read_nodes=[dict(label="A", node_id=1, room_id=9, product_type=3)])
        server.auth = b"Bearer test"
        server.config = config
        readers = []

        def resolve(**_):
            host, port = wire.server_address
            if readers:
                if refresh == "changed":
                    host = "127.0.0.2"
                elif refresh == "expired":
                    config["expires_at"] = 0
                elif refresh == "unverified":
                    raise ValueError("Missing current discovery")
            readers.append(YeelightReader(host, port))
            return readers[-1]

        server.parallel_room_probe = parallel
        gateway = Gateway(wire.server_address[0], "a", "b", "1")
        config["gateway_identity"] = gateway.identity
        monitor = site.RegisteredGatewayMonitor(config, track_interfaces=parallel)
        monitor.first_scan.set()
        monitor.latest = (time.monotonic(), gateway, ("test",))
        monitor.monitored_interfaces = lambda: ("test",)
        monitor.reader = Mock(side_effect=resolve)
        server.gateway_monitor = monitor
        workers = [threading.Thread(target=s.serve_forever, args=(0.01,)) for s in (wire, server)]
        for thread in workers:
            thread.start()

        def query(path="/room-property-observation", actor="u"):
            conn = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request("POST", path, json.dumps(dict(actor=actor, thread="t", request_id="b" * 32)),
                             {"Authorization": "Bearer test", "Content-Type": "application/json"})
                response = conn.getresponse()
                body = response.read()
                return response.status, json.loads(body) if response.status == 200 else None
            finally:
                conn.close()

        def local_reader(host, port=wire.server_address[1], timeout=3.0):
            return YeelightReader(host, port, timeout=timeout)

        try:
            with patch.object(site, "YeelightReader", local_reader if parallel else YeelightReader):
                yield query, calls, monitor, readers
        finally:
            release.set()
            for s in (wire, server):
                s.shutdown()
            for thread in workers:
                thread.join(timeout=2)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("fault", ["silent", "closed"])
@pytest.mark.parametrize("leg", ["topology", "node"])
@pytest.mark.parametrize("path", ["/room-property-observation", "/room-observation"])
def test_both_halves_are_fresh_after_interruption(fault, leg, path, parallel):
    with room_server({(leg, 1): fault}, parallel=parallel) as (query, calls, monitor, readers):
        code, reply = query(path)
        assert code == 200 and reply["request_id"] == "b" * 32
        device, = reply["devices"]
        assert device["state"]["power"] is True and device["display_name"] == "Room2"
        assert calls == {"topology": 2, "node": 2} and monitor.reader.call_count == 2
        assert all(reader.timeout == 3.0 for reader in readers)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("leg", ["node", "topology"])
@pytest.mark.parametrize("fault", ["denied", "invalid"])
def test_non_transport_error_wins_even_if_other_leg_closes(leg, fault, parallel):
    other = "node" if leg == "topology" else "topology"
    with room_server({(leg, 1): fault, (other, 1): "closed"}, parallel=parallel) as (query, calls, monitor, _):
        assert query() == (503, None)
        assert calls == {"node": 1, "topology": 1} and monitor.reader.call_count == 1


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("refresh", ["changed", "expired", "unverified"])
def test_second_attempt_requires_current_identity_and_approval(refresh, parallel):
    with room_server({("node", 1): "closed"}, refresh=refresh, parallel=parallel) as (query, calls, monitor, _):
        assert query() == (503, None)
        assert calls == {"node": 1, "topology": 1} and monitor.reader.call_count == 2


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("fault", ["moved", "closed", "denied"])
def test_never_falls_back_to_a_partial_snapshot_or_retries_twice(fault, parallel):
    with room_server({("node", 1): "closed", ("topology", 2): fault}, parallel=parallel) as (query, calls, monitor, _):
        assert query() == (503, None)
        assert calls == {"node": 2, "topology": 2} and monitor.reader.call_count == 2


@pytest.mark.parametrize("parallel", [False, True])
def test_no_retry_on_other_endpoints_and_no_reads_for_wrong_actor(parallel):
    with room_server({("node", 1): "closed"}, parallel=parallel) as (query, calls, monitor, _):
        assert query(actor="unknown") == (403, None)
        assert not calls and not monitor.reader.call_count
        assert query("/site-observations") == (503, None)
        assert calls == {"node": 1, "topology": 1} and monitor.reader.call_count == 1


@pytest.mark.parametrize("reason", [ConnectionResetError(), ConnectionRefusedError(), TimeoutError()])
def test_distinguish_socket_interruptions_without_changing_public_error_codes(monkeypatch, reason):
    import ldm.yeelight_room as wire

    monkeypatch.setattr(wire.socket, "create_connection", Mock(side_effect=reason))
    with pytest.raises(wire.GatewayReadInterrupted) as exc:
        YeelightReader("127.0.0.1").query("gateway_get.topology")
    expected = "gateway_timeout" if isinstance(reason, TimeoutError) else "gateway_protocol_or_connection_error"
    assert exc.value.code == expected


def test_deadline_is_not_reset_when_refresh_takes_too_long(monkeypatch):
    clock = [900.0]
    monkeypatch.setattr(site, "time", Mock(monotonic=lambda: clock[0]))
    start = YeelightReader("127.0.0.1")
    monitor = Mock()

    def refresh():
        clock[0] += 3.01
        return start

    monitor.reader.side_effect = refresh
    observation = Mock(side_effect=site.GatewayReadInterrupted("gateway_connection_closed"))
    monkeypatch.setattr(site, "observe_devices", observation)
    with pytest.raises(site.GatewayReadInterrupted):
        site.model_room_observation({"expires_at": time.time() + 10}, monitor, include_backlight=True, reader=start)
    observation.assert_called_once()
    monitor.reader.assert_called_once()


@pytest.mark.parametrize("change", ["same", "moved", "old", "network", "expired", "unverified", "port", "disabled"])
def test_parallel_room_never_uses_an_unverified_pair(monkeypatch, change):
    with room_server({}, parallel=True) as (query, calls, monitor, _):
        barrier = threading.Barrier(2, timeout=2)
        read = site.room_collections
        resolve = monitor.reader.side_effect
        convert = Mock(wraps=site.room_from_collections)
        monkeypatch.setattr(site, "room_from_collections", convert)
        if change == "disabled":
            monitor.track_interfaces = False
        if change == "old":
            monitor.latest = (time.monotonic() - 5, *monitor.latest[1:])

        def observe(reader):
            pair = read(reader)
            barrier.wait()
            return pair

        def probe(**kwargs):
            barrier.wait()
            assert not convert.called
            reader = resolve(**kwargs)
            if change == "moved":
                monitor.latest = None
            if change == "network":
                monitor.monitored_interfaces = lambda: ("other",)
            if change == "expired":
                monitor.config["expires_at"] = 0
            if change == "port":
                return YeelightReader(reader.host, 1)
            if change == "unverified":
                raise ValueError("no gateway")
            return reader

        monkeypatch.setattr(site, "room_collections", observe)
        monitor.reader.side_effect = probe
        code, reply = query()
        assert code == (200 if change == "same" else 503)
        assert convert.call_count == int(change == "same")
        if reply:
            assert reply["devices"][0]["state"]["power"] is False
        assert calls == ({} if change in ("old", "disabled") else {"node": 1, "topology": 1})


@pytest.mark.parametrize("reason", ["slow", "rescan", "moved"])
def test_slow_verification_discards_valid_rows_without_hiding_invalid_ones(monkeypatch, reason):
    faults = {("topology", 1): "moved"} if reason == "moved" else {}
    with room_server(faults, parallel=True) as (query, calls, monitor, _):
        read = site.room_collections
        ready = threading.Event()
        resolve = monitor.reader.side_effect

        def observe(reader):
            rows = read(reader)
            ready.set()
            return rows

        def probe(*, timings):
            assert ready.wait(2)
            if reason == "slow":
                time.sleep(0.2)
            else:
                timings["discovery"] = 1
            return resolve()

        monkeypatch.setattr(site, "room_collections", observe)
        monitor.reader.side_effect = probe
        code, result = query()
        if reason == "moved":
            assert code == 503 and calls == {"node": 1, "topology": 1}
        else:
            assert code == 200 and calls == {"node": 2, "topology": 2}
            assert result["devices"][0]["state"]["power"] is True
        monitor.reader.assert_called_once()
