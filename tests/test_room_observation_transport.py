"""Use real local sockets to test interruptions on the read-only employee room route."""

import http.client
import json
import socketserver
import threading
import time
from collections import Counter
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import site_lamp_status as site

from ldm.yeelight import YeelightReader


@contextmanager
def room_server(faults, *, refresh="same"):
    calls = Counter()
    lock = threading.Lock()
    release = threading.Event()

    class Gateway(socketserver.StreamRequestHandler):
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

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Gateway) as wire, site.ThreadingHTTPServer(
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

        server.gateway_monitor = Mock(reader=Mock(side_effect=resolve))
        workers = [threading.Thread(target=s.serve_forever, args=(0.01,)) for s in (wire, server)]
        for thread in workers:
            thread.start()

        def query(path="/room-property-observation", actor="u", headers=None):
            conn = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request("POST", path, json.dumps(dict(actor=actor, thread="t", request_id="b" * 32)),
                             {"Authorization": "Bearer test", "Content-Type": "application/json"})
                response = conn.getresponse()
                if headers is not None:
                    headers.update(response.getheaders())
                body = response.read()
                return response.status, json.loads(body) if response.status == 200 else None
            finally:
                conn.close()

        try:
            yield query, calls, server.gateway_monitor, readers
        finally:
            release.set()
            for s in (wire, server):
                s.shutdown()
            for thread in workers:
                thread.join(timeout=2)


@pytest.mark.parametrize("interrupted", [(), ("node",), ("topology",), ("node", "topology")])
def test_observation_times_both_parallel_legs_and_only_actual_retries(interrupted):
    headers = {}
    with room_server({(leg, 1): "closed" for leg in interrupted}) as (query, calls, monitor, _):
        code, body = query(headers=headers)
        count = 2 if interrupted else 1
        assert code == 200 and monitor.reader.call_count == count
        assert calls == {"topology": count, "node": count}
        assert "timing" not in json.dumps(body)
        assert set(item.split(";")[0] for item in headers["Server-Timing"].split(", ")) == {"resolve", "observe"}
        expected = {"node", "topology"}
        if interrupted:
            expected.add("renew")
            expected.update("first_" + leg + ("_interrupted" if leg in interrupted else "")
                            for leg in ("node", "topology"))
        pieces = headers["X-Office-Read-Timing"].split(", ")
        assert len(pieces) == len(expected)
        values = dict(piece.split(";dur=") for piece in pieces)
        assert values.keys() == expected
        assert all(0 <= float(value) < 60_000 for value in values.values())


def test_no_attempt_details_on_refusal_or_failure():
    with room_server({("node", 1): "denied"}) as (query, calls, _, _):
        for kwargs, code in (({"actor": "other"}, 403), ({}, 503)):
            headers = {}
            assert query(headers=headers, **kwargs) == (code, None)
            assert "X-Office-Read-Timing" not in headers
        assert calls == {"node": 1, "topology": 1}


@pytest.mark.parametrize("fault", ["silent", "closed"])
@pytest.mark.parametrize("leg", ["topology", "node"])
@pytest.mark.parametrize("path", ["/room-property-observation", "/room-observation"])
def test_both_halves_are_fresh_after_interruption(fault, leg, path):
    with room_server({(leg, 1): fault}) as (query, calls, monitor, readers):
        code, reply = query(path)
        assert code == 200 and reply["request_id"] == "b" * 32
        device, = reply["devices"]
        assert device["state"]["power"] is True and device["display_name"] == "Room2"
        assert calls == {"topology": 2, "node": 2} and monitor.reader.call_count == 2
        assert all(reader.timeout == 3.0 for reader in readers)


@pytest.mark.parametrize("leg", ["node", "topology"])
@pytest.mark.parametrize("fault", ["denied", "invalid"])
def test_non_transport_error_wins_even_if_other_leg_closes(leg, fault):
    other = "node" if leg == "topology" else "topology"
    with room_server({(leg, 1): fault, (other, 1): "closed"}) as (query, calls, monitor, _):
        assert query() == (503, None)
        assert calls == {"node": 1, "topology": 1} and monitor.reader.call_count == 1


@pytest.mark.parametrize("refresh", ["changed", "expired", "unverified"])
def test_second_attempt_requires_current_identity_and_approval(refresh):
    with room_server({("node", 1): "closed"}, refresh=refresh) as (query, calls, monitor, _):
        assert query() == (503, None)
        assert calls == {"node": 1, "topology": 1} and monitor.reader.call_count == 2


@pytest.mark.parametrize("fault", ["moved", "closed", "denied"])
def test_never_falls_back_to_a_partial_snapshot_or_retries_twice(fault):
    with room_server({("node", 1): "closed", ("topology", 2): fault}) as (query, calls, monitor, _):
        assert query() == (503, None)
        assert calls == {"node": 2, "topology": 2} and monitor.reader.call_count == 2


def test_no_retry_on_other_endpoints_and_no_reads_for_wrong_actor():
    with room_server({("node", 1): "closed"}) as (query, calls, monitor, _):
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
