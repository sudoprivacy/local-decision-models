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
def room_server(faults, *, refresh="same", mode="parallel", streams=None):
    calls = Counter()
    lock = threading.Lock()
    release = threading.Event()

    class Gateway(socketserver.StreamRequestHandler):
        def handle(self):
            packet = json.loads(self.rfile.readline())
            packets = [packet]
            if packet["id"] != 1:
                self.connection.settimeout(1)
                packets.append(json.loads(self.rfile.readline()))
                assert [p["method"] for p in packets] == ["gateway_get.topology", "gateway_get.node"]
                assert packets[1]["id"] == packet["id"] + 1
                assert packets[1]["params"] == {"id": 0}
            if streams is not None:
                streams.append(len(packets))
            for request in packets:
                if self.respond(request) is False:
                    return

        def respond(self, packet):
            name = packet["method"]
            assert name in ("gateway_get.node", "gateway_get.topology")
            typ = name.split(".")[1]
            with lock:
                calls[typ] += 1
                attempt = calls[typ]
            fault = faults.get((typ, attempt))
            if fault == "closed":
                return False
            if fault == "silent":
                release.wait(3)
                return False
            if fault == "invalid":
                self.wfile.write(b"invalid-json\r\n")
                return False
            reply = {"id": packet["id"]}
            if fault == "wrong":
                reply["id"] += 1
            if fault == "push":
                event = {"id": packet["id"], "method": "gateway_post.prop", "nodes": []}
                self.wfile.write(json.dumps(event).encode() + b"\r\n")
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

        server.gateway_monitor = Mock(reader=Mock(side_effect=resolve), room_read_mode=mode)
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

        try:
            yield query, calls, server.gateway_monitor, readers
        finally:
            release.set()
            for s in (wire, server):
                s.shutdown()
            for thread in workers:
                thread.join(timeout=2)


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


@pytest.mark.parametrize("mode", ["ordered-recovery", "ordered"])
def test_explicit_read_transport_is_limited_to_room_status(mode):
    parser = site.status_parser()
    args = ["--config", "example.json"]
    assert site.status_monitor({}, parser.parse_args(args)).room_read_mode == "parallel"
    assert site.status_monitor({}, parser.parse_args(args + ["--room-read-mode", mode])).room_read_mode == mode
    streams = []
    with room_server({}, mode=mode, streams=streams) as (query, _, _, _):
        assert query(actor="other") == (403, None)
        assert not streams
        assert query("/site-observations")[0] == 200
        assert streams == [1, 1]
        streams.clear()
        assert query()[0] == 200
        assert streams == ([2] if mode == "ordered" else [1, 1])


@pytest.mark.parametrize("mode", ["ordered-recovery", "ordered"])
@pytest.mark.parametrize("path", ["/room-property-observation", "/room-observation"])
def test_recovery_uses_one_new_stream_and_two_new_replies(mode, path):
    streams = []
    with room_server({("node", 1): "closed", ("node", 2): "push"}, mode=mode, streams=streams) as fixture:
        query, calls, monitor, _ = fixture
        code, reply = query(path)
        assert code == 200 and monitor.reader.call_count == 2
        assert calls == {"node": 2, "topology": 2}
        assert streams == ([2, 2] if mode == "ordered" else [1, 1, 2])
        device, = reply["devices"]
        assert device["display_name"] == "Room2" and device["state"]["power"] is True


@pytest.mark.parametrize("mode", ["ordered-recovery", "ordered"])
@pytest.mark.parametrize("failure", ["denied", "wrong", "invalid", "moved", "closed"])
def test_failed_ordered_pair_never_uses_old_rows_or_a_third_attempt(mode, failure):
    with room_server({("node", 1): "closed", ("topology", 2): failure}, mode=mode) as fixture:
        query, calls, monitor, _ = fixture
        assert query() == (503, None)
        assert calls["topology"] == 2 and monitor.reader.call_count == 2


@pytest.mark.parametrize("failure", ["denied", "wrong", "invalid", "moved"])
def test_ordered_invalid_first_pair_never_retries(failure):
    with room_server({("node" if failure != "moved" else "topology", 1): failure}, mode="ordered") as fixture:
        query, _, monitor, _ = fixture
        assert query() == (503, None)
        assert monitor.reader.call_count == 1


@pytest.mark.parametrize("refresh", ["changed", "expired", "unverified"])
def test_ordered_recovery_requires_fresh_gateway_and_registration(refresh):
    streams = []
    with room_server({("node", 1): "closed"}, refresh=refresh, mode="ordered-recovery", streams=streams) as fixture:
        query, _, monitor, _ = fixture
        assert query() == (503, None)
        assert monitor.reader.call_count == 2 and streams == [1, 1]


def test_recovery_setting_is_read_only_on_failure_and_bound_to_configuration(tmp_path):
    import hashlib

    flags = ["--config", str(tmp_path / "status.json")]
    parser = site.status_parser()
    config = {"thread": "room", "actor": "account", "read_nodes": [{"label": "A"}]}
    monitor = site.status_monitor(config, parser.parse_args(flags))
    assert not site._ordered_recovery(config, monitor)
    marker = tmp_path / "room-read-recovery.txt"
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    value = b"ordered-recovery-v1 " + hashlib.sha256(encoded).hexdigest().encode()
    for wrong in (b"", b"ordered-v1", value[:-1], value + b"x"):
        marker.write_bytes(wrong)
        assert not site._ordered_recovery(config, monitor)
    marker.write_bytes(value)
    assert site._ordered_recovery(config, monitor)
    assert not site._ordered_recovery({**config, "thread": "another"}, monitor)
    assert not site._ordered_recovery({**config, "read_nodes": []}, monitor)
    explicit = site.status_monitor(config, parser.parse_args(flags + ["--room-read-mode", "parallel"]))
    assert not site._ordered_recovery(config, explicit)
    marker.write_bytes(b"off")
    assert not site._ordered_recovery(config, monitor)


def test_recovery_does_not_accept_late_ordered_replies(monkeypatch):
    from ldm.yeelight_room import GroupReadbackSession

    clock = [10.0]
    monkeypatch.setattr(site, "time", Mock(monotonic=lambda: clock[0]))
    reader = YeelightReader("127.0.0.1")
    monitor = Mock(room_read_mode="ordered-recovery", reader=Mock(return_value=reader))
    original = Mock(side_effect=site.GatewayReadInterrupted("gateway_connection_closed"))
    monkeypatch.setattr(site, "observe_devices", original)

    def late(*args):
        clock[0] += 3.01
        return [], []

    monkeypatch.setattr(GroupReadbackSession, "poll", late)
    with pytest.raises(site.GatewayReadInterrupted, match="gateway_timeout"):
        site.model_room_observation({"expires_at": time.time() + 10}, monitor, include_backlight=True, reader=reader)
    original.assert_called_once()
    monitor.reader.assert_called_once()
