import copy
import hashlib
import json
import os
import socketserver
import subprocess
import sys
import threading
from contextlib import closing, contextmanager
from pathlib import Path
from textwrap import dedent

import pytest

from ldm.contracts import DomainError, HomeRequest
from ldm.home_mock import MockGateway, home_mock
from ldm.yeelight import YeelightReader, exchange


@contextmanager
def scripted_gateway(reply):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            request = json.loads(self.rfile.readline())
            for fragment in reply(request):
                self.wfile.write(fragment)
                self.wfile.flush()

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield YeelightReader(*server.server_address)
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_wire_replay_requires_approval_and_reads_back_state(tmp_path):
    result = home_mock(tmp_path)
    assert result["inventory_counts"] == {"nodes": 2, "rooms": 1, "groups": 1, "scenes": 1}
    assert [row["result"]["status"] for row in result["blocked_or_deferred"]] == [
        "confirmation_required",
        "denied",
        "clarify",
        "manual_fallback",
        "denied",
    ]
    assert result["confirmed_reading"]["state"] == {"p": True, "l": 70, "ct": 4000}
    assert result["mock_commands_sent"] == 1
    assert result["physical_commands_sent"] == 0
    assert result["offline"]["reason"] == "mock_device_offline"
    assert result["physical_device_acceptance"] is False
    assert json.loads((tmp_path / "home-mock-receipt.json").read_text()) == result


def test_live_reader_rejects_writes_before_opening_a_connection(monkeypatch):
    def forbidden_connection(*_args, **_kwargs):
        pytest.fail("a write reached the read-only transport")

    monkeypatch.setattr("ldm.yeelight.exchange", forbidden_connection)
    with pytest.raises(DomainError, match="gateway_read_only"):
        YeelightReader("127.0.0.1").query("gateway_set.prop")


@pytest.mark.parametrize("node_id", [0, 5])
@pytest.mark.parametrize("compatibility_mode", [False, True])
@pytest.mark.parametrize("archive_first", [False, True])
def test_ordered_room_read_matches_only_explicit_replies_and_falls_back(compatibility_mode, archive_first, node_id):
    archive = os.environ.get("LDM_NAMED_FIELD_ARCHIVE")
    if archive_first:
        if not archive:
            pytest.skip("Requires the separately delivered office field archive")
        from site_field_process import NAMED_LAMP_RELEASE

        assert hashlib.sha256(Path(archive).read_bytes()).hexdigest() == NAMED_LAMP_RELEASE

    seen = []
    topology = [{"id": 5, "nt": 2, "roomid": 19}]
    nodes = [{"id": 5, "params": {"p": False}}]

    class Gateway(socketserver.StreamRequestHandler):
        def handle(self):
            calls = []
            seen.append(calls)
            self.request.settimeout(1)
            for _ in range(2):
                line = self.rfile.readline()
                if not line:
                    break
                request = json.loads(line)
                calls.append(request["method"])
                reply = {"id": request["id"]}
                if request["method"] == "gateway_get.topology":
                    reply.update(method="gateway_post.topology", nodes=topology)
                else:
                    assert request["method"] == "gateway_get.node" and request["params"] == {"id": node_id}
                    reply["nodes"] = nodes
                frame = (json.dumps(reply) + "\r\n").encode()
                self.wfile.write(frame[:4])
                self.wfile.write(frame[4:])
                if len(calls) == 1 and request["method"] == "gateway_get.topology":
                    # Even a prop notification carrying the next request ID cannot confirm a node read.
                    self.wfile.write(b'{"id":2,"method":"gateway_post.prop","nodes":[{"id":5,"params":{"p":true}}]}\r\n')
                self.wfile.flush()
                if compatibility_mode:
                    break

    with socketserver.TCPServer(("127.0.0.1", 0), Gateway) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            if archive_first:
                # Match field_cli.py's resident worker: the reviewed archive owns ldm.
                src = Path(__file__).resolve().parents[1] / "src" / "ldm"
                program = dedent("""
                    import json, sys
                    from pathlib import Path
                    sys.path.insert(0, sys.argv[1])
                    sys.path.insert(1, str(Path(sys.argv[2]).parents[1] / "packaging" / "office-windows"))
                    import ldm, ldm.lamp_control
                    ldm.__path__.append(sys.argv[2])
                    from ldm.yeelight import YeelightReader
                    from group_lamp_power import RoomSample
                    from ldm.yeelight_room import LampReadback
                    node_id = int(sys.argv[4])
                    reader = YeelightReader("127.0.0.1", int(sys.argv[3]))
                    assert not hasattr(reader, "read_room_after_write")
                    rows = []
                    for _ in range(2):
                        if node_id:
                            sample = LampReadback(reader, node_id)
                            rows.append([sample.query("gateway_get.topology"), sample.query("gateway_get.node", node_id)])
                        else:
                            sample = RoomSample(reader, initial=False, after_write=True)
                            rows.append([sample.topology, sample.nodes])
                    print(json.dumps(rows))
                """)
                result = subprocess.run(
                    [sys.executable, "-B", "-c", program, archive, str(src), str(server.server_address[1]), str(node_id)],
                    capture_output=True, text=True, check=True, timeout=15,
                )
                assert json.loads(result.stdout) == [[topology, nodes]] * 2
            else:
                reader = YeelightReader(*server.server_address)
                for _ in range(2):
                    if node_id:
                        from ldm.yeelight_room import LampReadback
                        sample = LampReadback(reader, node_id)
                        assert sample.query("gateway_get.topology") == topology
                        assert sample.query("gateway_get.node", node_id) == nodes
                        with pytest.raises(ValueError):
                            sample.query("gateway_get.node", node_id + 1)
                    else:
                        assert reader.read_room_after_write() == (topology, nodes)
        finally:
            server.shutdown()
            worker.join(2)
    full = ["gateway_get.topology", "gateway_get.node"]
    fallback = [[full[0]], [full[1]]]
    assert seen == ([[full[0]], *fallback, *fallback] if compatibility_mode else [full, full])


@pytest.mark.parametrize("rejected_id", [1, 2])
def test_ordered_room_read_propagates_gateway_rejection_without_retry(rejected_id):
    requests = []

    def rejected(request):
        requests.append(request)
        return [(json.dumps({"id": rejected_id, "error": "read_denied"}) + "\r\n").encode()]

    with scripted_gateway(rejected) as reader:
        with pytest.raises(DomainError, match="gateway_request_rejected"):
            reader.read_room_after_write()
    assert requests == [{"id": 1, "method": "gateway_get.topology"}]


def test_low_confidence_wrong_space_and_offline_leave_mock_state_unchanged():
    with MockGateway() as gateway:
        before = gateway.reader().query("gateway_get.node", 101)
        confirmed = HomeRequest(intent="reading", human_confirmed=True)
        assert gateway.reading(confirmed, "owner", [0.34, 0.33, 0.33])["status"] == "clarify"
        assert (
            gateway.reading(
                HomeRequest(intent="reading", space="guest_room", human_confirmed=True),
                "owner",
                [0.95, 0.03, 0.02],
            )["status"]
            == "denied"
        )
        gateway.set_online(False)
        assert gateway.reading(confirmed, "owner", [0.95, 0.03, 0.02])["status"] == "manual_fallback"
        assert gateway.reader().query("gateway_get.node", 101)[0]["params"] == before[0]["params"]
        assert gateway.mock_commands_sent == 0


def test_mock_write_updates_only_the_addressed_online_lamp():
    with MockGateway() as gateway:
        extra = copy.deepcopy(gateway.nodes[0])
        extra.update(id=105, n="Second test light")
        gateway.nodes.append(extra)
        primary = gateway.reader().query("gateway_get.node", 101)

        def set_power(node_id):
            return exchange(*gateway.address, {
                "id": 7, "method": "gateway_set.prop",
                "nodes": [{"id": node_id, "nt": 2, "set": {"p": True}}],
            })

        assert set_power(105)["result"] == "ok"
        assert gateway.reader().query("gateway_get.node", 105)[0]["params"]["p"] is True
        extra["o"] = False
        for unavailable in (105, 102, 999):
            with pytest.raises(DomainError, match="gateway_request_rejected"):
                set_power(unavailable)
        assert gateway.reader().query("gateway_get.node", 101) == primary
        assert gateway.mock_commands_sent == 1


def test_invalid_mock_write_is_atomic():
    with MockGateway() as gateway:
        initial = gateway.reader().query("gateway_get.node", 101)
        with pytest.raises(DomainError, match="gateway_request_rejected"):
            exchange(
                *gateway.address,
                {
                    "id": 7,
                    "method": "gateway_set.prop",
                    "nodes": [{"id": 101, "nt": 2, "set": {"p": True, "l": 0}}],
                },
            )
        assert gateway.reader().query("gateway_get.node", 101) == initial
        assert gateway.mock_commands_sent == 0


def test_client_correlates_ids_and_reassembles_fragmented_frames():
    def reply(request):
        notification = b'{"method":"gateway_post.event","id":999,"nodes":[]}\r\n'
        response = json.dumps({"id": request["id"], "rooms": [{"id": 8, "n": "Synthetic"}]}).encode()
        return [notification + response[:5], response[5:17], response[17:] + b"\r\n"]

    with scripted_gateway(reply) as reader:
        assert reader.query("gateway_get.room") == [{"id": 8, "n": "Synthetic"}]


@pytest.mark.parametrize(
    "response,code",
    [
        (b"PRIVATE_RAW_ERROR\r\n", "gateway_protocol_or_connection_error"),
        (b"[]\r\n", "gateway_invalid_response"),
        (b'{"id":1,"rooms":"PRIVATE_RAW_RECORD"}\r\n', "gateway_invalid_inventory"),
        (b"", "gateway_connection_closed"),
    ],
)
def test_malformed_and_closed_gateway_responses_fail_without_echo(response, code):
    with scripted_gateway(lambda _request: [response]) as reader:
        with pytest.raises(DomainError) as error:
            reader.query("gateway_get.room")
    assert error.value.code == code
    assert "PRIVATE" not in str(error.value)


def test_client_limits_total_response_bytes(monkeypatch):
    monkeypatch.setattr("ldm.yeelight.MAX_RESPONSE_BYTES", 64)
    with scripted_gateway(lambda _request: [b"x" * 65]) as reader:
        with pytest.raises(DomainError, match="gateway_response_too_large"):
            reader.query("gateway_get.room")


def test_gateway_silence_is_bounded_by_the_read_budget():
    accepted = threading.Event()
    release = threading.Event()

    def no_reply(_request):
        accepted.set()
        release.wait(5)
        return []

    with scripted_gateway(no_reply) as reader:
        reader.timeout = 1.0
        try:
            with pytest.raises(DomainError, match="gateway_timeout"):
                reader.query("gateway_get.room")
        finally:
            release.set()
    assert accepted.is_set()


@pytest.mark.parametrize("host", ["example.com", "8.8.8.8", "0.0.0.0", "224.0.0.251"])
def test_gateway_must_be_an_explicit_local_address(host):
    with pytest.raises(DomainError, match="gateway_private_ipv4_required"):
        YeelightReader(host)


def test_paired_read_timing_keeps_compatibility_fallback_distinct(monkeypatch):
    from types import SimpleNamespace

    from ldm import yeelight_room as wire

    ticks = 0
    calls = []

    def ordered(*_args):
        nonlocal ticks
        calls.append("ordered")
        ticks += 250
        raise wire.GatewayReadInterrupted("gateway_timeout")

    def query(method, *_args):
        nonlocal ticks
        calls.append(method)
        ticks += {"gateway_get.topology": 350, "gateway_get.node": 31}[method]
        return []

    monkeypatch.setattr(wire, "_ordered_room", ordered)
    monkeypatch.setattr(wire, "time", SimpleNamespace(monotonic=lambda: ticks / 1000))
    reader = SimpleNamespace(query=query)
    first = wire.LampReadback(reader, 5)
    assert first.timing == {"ordered_ms": 250, "topology_ms": 350, "node_ms": 31}
    assert wire.LampReadback.try_before(reader, 5, 3) is None
    second = wire.LampReadback(reader, 5)
    assert second.timing == {"topology_ms": 350, "node_ms": 31}
    assert calls == ["ordered", "gateway_get.topology", "gateway_get.node",
                     "gateway_get.topology", "gateway_get.node"]


class _LampSocket:
    """Wire fixtures can leave a fragmented notification for the next poll."""

    def __init__(self, fault=None, *, selector=5):
        self.selector = selector
        self.closed = False
        self.packets = []
        self.chunks = []
        self.fault = fault

    def settimeout(self, value):
        assert 0 < value <= .25

    def sendall(self, packet):
        first, second = (json.loads(row) for row in packet.splitlines())
        assert first["method"] == "gateway_get.topology"
        assert second["method"] == "gateway_get.node" and second["params"] == {"id": self.selector}
        assert second["id"] == first["id"] + 1 and not self.closed
        self.packets.append(first["id"])
        topology = {"id": first["id"], "method": "gateway_post.topology", "nodes": [{"id": 5}]}
        state = {"id": second["id"], "nodes": [{"id": 5, "params": {"p": len(self.packets) == 2}}]}
        if len(self.packets) == 2:
            if self.fault == "closed":
                self.chunks.append(b"")
                return
            if self.fault == "timeout":
                return
            if self.fault == "stale":
                state["id"] = self.packets[0] + 1
            if self.fault == "denied":
                state["error"] = "no"
            if self.fault == "inventory":
                state["nodes"] = None
            if self.fault == "order":
                state, topology = topology, state
        notice = {"id": second["id"], "method": "gateway_post.prop", "nodes": [{"id": 5, "params": {"p": True}}]}

        def frame(row):
            return json.dumps(row).encode() + b"\r\n"

        # Leave the rest of a push in the kernel receive queue until the next poll.
        self.chunks.extend([frame(topology) + frame(notice) + frame(state) + frame(notice)[:6], frame(notice)[6:]])

    def recv(self, count):
        if not self.chunks:
            raise TimeoutError
        part = self.chunks.pop(0)
        assert len(part) <= count
        return part

    def close(self):
        self.closed = True


@pytest.mark.parametrize("fault", ["closed", "timeout", "stale", "order", "inventory", "denied", "endpoint",
                                    "last_slot", "slow", "both_closed", "rejected_retry", "before_first",
                                    "missed_slot", "disconnected", "no_time"])
def test_recover_only_transport_interruptions_between_group_observations(monkeypatch, fault):
    from types import SimpleNamespace

    from ldm import yeelight_room as wire
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import group_lamp_power as group

    clock = [1.0]
    monkeypatch.setattr(group, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    first = _LampSocket(fault if fault in {"stale", "order", "inventory", "denied", "timeout"} else "closed",
                        selector=0)
    second = _LampSocket(selector=0)
    connections = []
    fallback = []
    timing = {}
    reader = YeelightReader("127.0.0.1", 12345)
    monkeypatch.setattr(reader, "query", lambda method, *args: fallback.append(method) or [])

    def connect(endpoint, timeout):
        assert endpoint == (reader.host, reader.port)
        connections.append(timeout)
        if len(connections) == 1:
            if fault == "before_first":
                raise ConnectionResetError
            return first
        assert first.closed and len(connections) == 2
        if fault in {"both_closed", "disconnected"}:
            raise ConnectionResetError
        if fault == "rejected_retry":
            second.chunks.append(json.dumps({"id": first.packets[-1] + 2, "error": "no"}).encode() + b"\r\n")
        return second

    monkeypatch.setattr(wire.socket, "create_connection", connect)
    with closing(group._ScheduledGroupReadback(reader, timing)) as session:
        session.future_slots = (1.25, 1.50)
        session.read(reader)
        if fault == "before_first":
            assert not timing and len(connections) == 1
            assert fallback == ["gateway_get.topology", "gateway_get.node"]
            return
        if fault == "last_slot":
            session.future_slots = ()
            session.read(reader)
            assert not timing and len(connections) == 1
            assert fallback == ["gateway_get.topology", "gateway_get.node"]
            return
        if fault == "endpoint":
            reader.port += 1
        if fault == "disconnected":
            session.close()
            with pytest.raises(wire.GatewayReadInterrupted):
                session.read(reader)
            assert timing == {"stream_interruptions": 1} and len(connections) == 2 and not fallback
            return
        receive = first.recv

        def delayed(count):
            clock[0] = {"slow": 1.22, "missed_slot": 1.30, "no_time": 1.52}.get(fault, 1.05)
            return receive(count)

        monkeypatch.setattr(first, "recv", delayed)
        if fault in {"closed", "timeout", "missed_slot"}:
            assert session.read(reader)[0] == [{"id": 5}]
            assert second.packets == [first.packets[-1] + 2]
            assert connections[1] == pytest.approx(.175)
            assert timing == {"stream_interruptions": 1, "stream_reconnects": 1, "stream_recovered": 1}
        else:
            with pytest.raises(DomainError) as error:
                session.read(reader)
            if fault == "rejected_retry":
                assert error.value.code == "gateway_request_rejected"
            retries = int(fault in {"both_closed", "rejected_retry"})
            assert len(connections) == 1 + retries
            assert timing.get("stream_reconnects", 0) == retries and "stream_recovered" not in timing
            assert timing.get("stream_interruptions", 0) == int(bool(retries) or fault in ("slow", "no_time"))
        assert first.closed and not fallback and getattr(reader, "_try_ordered_room_reads", True)


@pytest.mark.parametrize("fault", [None, "stale", "order", "inventory", "denied", "endpoint", "node", "reader",
                                    "timeout", "closed"])
def test_group_session_reads_two_fresh_replies_each_time(monkeypatch, fault):
    from ldm import yeelight_room as wire

    conn = _LampSocket(fault, selector=0)
    sockets = [conn]
    monkeypatch.setattr(wire.socket, "create_connection", lambda *a, **k: sockets.pop())
    reader = YeelightReader("127.0.0.1", 12345)
    with closing(wire.GroupReadbackSession(reader)) as session:
        before = wire.read_room_after_write(reader, session=session)
        assert before[1][0]["params"]["p"] is False
        seen = []

        def fallback(method, *args):
            assert conn.closed
            seen.append((method, args))
            return [{"id": 5}]

        if fault == "endpoint":
            reader.port += 1
        if fault == "reader":
            reader = YeelightReader("127.0.0.1", 12345)
        monkeypatch.setattr(reader, "query", fallback)
        if fault is None:
            after = wire.read_room_after_write(reader, session=session)
            assert after[1][0]["params"]["p"] is True
            assert conn.packets == [conn.packets[0], conn.packets[0] + 2]
        elif fault in ("timeout", "closed"):
            wire.read_room_after_write(reader, session=session)
            assert seen == [("gateway_get.topology", ()), ("gateway_get.node", (0,))]
            assert not reader._try_ordered_room_reads
        else:
            with pytest.raises(DomainError):
                wire.read_room_after_write(reader, node_id=5 if fault == "node" else 0, session=session)
            assert conn.closed and seen == []
    assert conn.closed and not sockets


@pytest.mark.parametrize("fault", [None, "stale", "order", "inventory", "denied", "endpoint", "closed", "timeout"])
def test_preflight_requires_two_distinct_samples_and_no_fallback(monkeypatch, fault):
    from ldm import yeelight_room as wire

    conn = _LampSocket(fault, selector=0)
    sockets = [conn]
    monkeypatch.setattr(wire.socket, "create_connection", lambda *a, **k: sockets.pop())
    reader = YeelightReader("127.0.0.1", 12345, timeout=.25)
    monkeypatch.setattr(reader, "query", lambda *a: pytest.fail("no pre-write fallback"))
    with closing(wire.GroupPreflightSession(reader)) as session:
        with pytest.raises(DomainError):
            session.sample(reader, initial=False)
        before = session.sample(reader, initial=True)
        assert before[1][0]["params"]["p"] is False
        with pytest.raises(DomainError):
            session.sample(reader, initial=True)
        if fault == "endpoint":
            reader.port += 1
        if fault is None:
            after = session.sample(reader, initial=False)
            assert after[1][0]["params"]["p"] is True
            assert conn.packets[0] + 2 < conn.packets[1]
        else:
            with pytest.raises(DomainError):
                session.sample(reader, initial=False)
            assert conn.closed
        for repeated in (True, False, None):
            with pytest.raises(DomainError):
                session.sample(reader, initial=repeated)
    assert conn.closed and not sockets
    assert len(conn.packets) == (1 if fault == "endpoint" else 2)


def _lamp_series(monkeypatch, fault=None):
    from ldm import yeelight_room as wire

    connection = _LampSocket(fault)
    sockets = [connection]
    monkeypatch.setattr(wire.socket, "create_connection", lambda *a, **k: sockets.pop())
    reader = YeelightReader("127.0.0.1", 12345)
    session = wire.LampReadbackSession(reader, 5)
    first = wire.LampReadback(reader, 5, session=session)
    assert first.nodes[0]["params"]["p"] is False
    assert set(first.timing) == {"connect_poll_ms"}
    return wire, reader, session, connection


def test_readback_series_matches_both_new_replies_across_fragmented_push(monkeypatch):
    wire, reader, session, connection = _lamp_series(monkeypatch)
    with closing(session):
        second = wire.LampReadback.try_before(reader, 5, wire.time.monotonic() + .25, session=session)
        assert set(second.timing) == {"reuse_ms"}
        assert second.query("gateway_get.node", 5)[0]["params"]["p"] is True
        assert connection.packets[1] == connection.packets[0] + 2
    assert connection.closed


@pytest.mark.parametrize("fault", ["stale", "order", "inventory", "denied", "endpoint", "node", "reader"])
def test_readback_series_never_confirms_or_retries_bad_replies(monkeypatch, fault):
    wire, reader, session, connection = _lamp_series(monkeypatch, fault)
    if fault == "endpoint":
        reader.port += 1
    if fault == "reader":
        reader = YeelightReader("127.0.0.1", 12345)
    with pytest.raises(DomainError) as error:
        wire.LampReadback(reader, 6 if fault == "node" else 5, session=session)
    assert not isinstance(error.value, wire.GatewayReadInterrupted)
    assert connection.closed and getattr(reader, "_try_ordered_room_reads", True)
    assert len(connection.packets) == (1 if fault in {"reader", "node", "endpoint"} else 2)


@pytest.mark.parametrize("fault", ["closed", "timeout"])
def test_interrupted_session_releases_socket_before_compatibility_reads(monkeypatch, fault):
    wire, reader, session, connection = _lamp_series(monkeypatch, fault)
    seen = []

    def fallback(method, *args):
        assert connection.closed
        seen.append((method, args))
        return [{"id": 5}]

    monkeypatch.setattr(reader, "query", fallback)
    second = wire.LampReadback(reader, 5, session=session)
    assert set(second.timing) == {"reuse_ms", "topology_ms", "node_ms"}
    assert seen == [("gateway_get.topology", ()), ("gateway_get.node", (5,))]
    assert reader._try_ordered_room_reads is False and session.stream is None


def test_missed_optional_read_does_not_change_poll_mode_or_retry(monkeypatch):
    wire, reader, session, connection = _lamp_series(monkeypatch, "timeout")
    assert wire.LampReadback.try_before(reader, 5, wire.time.monotonic() + .25, session=session) is None
    assert connection.closed and getattr(reader, "_try_ordered_room_reads", True)
    fresh = _LampSocket()
    monkeypatch.setattr(wire.socket, "create_connection", lambda *a, **k: fresh)
    with closing(session):
        sample = wire.LampReadback(reader, 5, session=session)
        assert set(sample.timing) == {"connect_poll_ms"}
        assert fresh.packets[0] == connection.packets[1] + 2
    assert fresh.closed


@pytest.mark.parametrize("case", ["same", "power", "kelvin", "brightness", "renamed", "stale_id",
                                  "rejected", "duplicate", "wrong", "push", "partial", "mismatch", "timeout"])
@pytest.mark.parametrize("first", [False, True])
def test_node_hint_only_allows_waiting_on_the_same_reply(monkeypatch, case, first):
    from ldm import yeelight_room as wire

    base = {"id": 5, "n": "test", "pt": 3, "o": True, "params": {"p": False, "l": 90, "ct": 4000}}
    if first:
        connection = _LampSocket(None)
        monkeypatch.setattr(wire.socket, "create_connection", lambda *a, **k: connection)
        reader = YeelightReader("127.0.0.1", 12345)
        session = wire.LampReadbackSession(reader, 5, verified_nodes=[base])
        assert session.stream is None
    else:
        wire, reader, session, connection = _lamp_series(monkeypatch)
        assert not session.can_probe
        session.remember_unchanged([base])
    assert session.can_probe

    def respond(data):
        request, = map(json.loads, data.splitlines())
        assert request["method"] == "gateway_get.node" and request["params"] == {"id": 5}
        node = json.loads(json.dumps(base))
        reply = {"id": request["id"], "nodes": [node]}
        if case == "power":
            node["params"]["p"] = True
        if case == "brightness":
            node["params"]["l"] = 89
        if case == "kelvin":
            node["params"]["ct"] = 3999
        if case == "renamed":
            node["n"] = "another"
        if case == "stale_id":
            reply["id"] -= 2
        if case == "wrong":
            node["id"] = 17
        if case == "partial":
            node.pop("params")
        if case == "duplicate":
            reply["nodes"].append(node)
        if case == "rejected":
            reply["error"] = "no"
        if case == "push":
            reply["method"] = "gateway_post.prop"
        if case != "timeout":
            connection.chunks.append(json.dumps(reply).encode() + b"\r\n")

    monkeypatch.setattr(connection, "sendall", respond)
    if case in {"same", "power", "brightness", "kelvin", "renamed"}:
        assert session.unchanged(reader, 5, .060) is (case == "same")
        session.close()
    else:
        with pytest.raises(DomainError):
            session.unchanged(reader, 7 if case == "mismatch" else 5, .060)
    assert not session.can_probe
    # With no open socket, mismatched input is rejected before connecting.
    assert connection.closed is not (first and case == "mismatch")
