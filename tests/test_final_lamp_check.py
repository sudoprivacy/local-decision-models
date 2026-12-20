"""The pre-dispatch check uses a fresh, bounded, read-only stream."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ldm import yeelight_room as room
from ldm.contracts import DomainError


class Stream:
    def __init__(self):
        self.sent = []
        self.fragments = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.closed = True

    def getpeername(self):
        return ("127.0.0.1", 65443)

    def settimeout(self, wait):
        assert 0 < wait <= 3

    def sendall(self, data):
        self.sent.append(json.loads(data))

    def recv(self, size):
        piece = self.fragments.pop(0)
        assert len(piece) <= size
        return piece


@pytest.fixture
def stream(monkeypatch):
    conn = Stream()

    def connect(address, timeout):
        assert not conn.sent and not conn.closed and address == ("127.0.0.1", 65443)
        return conn

    monkeypatch.setattr(room.socket, "create_connection", connect)
    monkeypatch.setattr(room.secrets, "randbelow", lambda _: 40)
    return conn


READER = SimpleNamespace(host="127.0.0.1", port=65443, timeout=3)
POLICY = SimpleNamespace(node_id=101)
TOPOLOGY = b'{"id":1,"method":"gateway_post.topology","nodes":[{"id":101}]}\r\n'
NOTIFY = b'{"id":42,"method":"gateway_post.prop","nodes":[{"id":101,"p":false}]}\r\n'
NODE = b'{"id":42,"nodes":[{"id":101,"p":true}]}\r\n'


def read(reader, policy):
    assert reader.query("gateway_get.topology") == [{"id": policy.node_id}]
    return reader.query("gateway_get.node", policy.node_id)


def test_reservation_never_sends_before_verified_use_and_cannot_be_reused(stream):
    stream.fragments = [TOPOLOGY.replace(b'":1,', b'":32808,'), NODE]
    with ThreadPoolExecutor(max_workers=1) as pool, room.reserve_lamp_stream(READER, pool) as check:
        pool.submit(lambda: None).result()
        assert not stream.sent
        assert check(READER, POLICY, read) == [{"id": 101, "p": True}]
        with pytest.raises(DomainError, match="unexpected_lamp_endpoint"):
            check(READER, POLICY, read)
    assert stream.closed and [r["id"] for r in stream.sent] == [32808, 42]


@pytest.mark.parametrize("fault", ["unused", "address", "port", "peer", "stale_reply", "refusal"])
def test_reserved_stream_cannot_change_endpoint_or_replay_an_old_reply(stream, fault):
    reader = SimpleNamespace(**vars(READER))
    if fault == "address":
        reader.host = "127.0.0.2"
    elif fault == "port":
        reader.port += 1
    elif fault == "peer":
        stream.getpeername = lambda: ("127.0.0.2", 65443)
    stream.fragments = [TOPOLOGY if fault == "stale_reply" else b'{"id":32808,"error":"denied"}\r\n']
    with ThreadPoolExecutor(max_workers=1) as pool, room.reserve_lamp_stream(READER, pool) as check:
        pool.submit(lambda: None).result()
        if fault != "unused":
            with pytest.raises(DomainError):
                check(reader, POLICY, read)
    assert stream.closed
    assert len(stream.sent) == (1 if fault in {"stale_reply", "refusal"} else 0)


def test_late_handshake_is_discarded_before_any_query(stream, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(room, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def fresh(reader, policy, validate):
        assert stream.closed and not stream.sent
        assert (reader, policy, validate) == (READER, POLICY, read)
        return "fresh"

    monkeypatch.setattr(room, "final_lamp_state", fresh)
    with ThreadPoolExecutor(max_workers=1) as pool, room.reserve_lamp_stream(READER, pool) as check:
        clock[0] += 0.26
        assert check(READER, POLICY, read) == "fresh"


def test_final_check_waits_for_validation_and_ignores_fragmented_notifications(stream):
    stream.fragments = [TOPOLOGY[:4], TOPOLOGY[4:] + NOTIFY[:2], NOTIFY[2:] + NODE[:5], NODE[5:]]

    def native(reader, policy):
        assert reader.query("gateway_get.topology") == [{"id": policy.node_id}]
        assert stream.sent == [{"id": 1, "method": "gateway_get.topology"}]
        return reader.query("gateway_get.node", policy.node_id)

    assert room.final_lamp_state(READER, POLICY, native) == [{"id": 101, "p": True}]
    assert stream.sent[1] == {"id": 42, "method": "gateway_get.node", "params": {"id": 101}}
    assert stream.closed


@pytest.mark.parametrize(
    "chunks",
    [
        [b""],
        [TOPOLOGY, b""],
        [TOPOLOGY, NODE[:10], b""],
        [TOPOLOGY + NODE],
        [TOPOLOGY + NODE[:3], NODE[3:]],
        [TOPOLOGY, NOTIFY, b""],
        [TOPOLOGY, b'{"id":42,"error":"denied"}\r\n'],
        [TOPOLOGY, b'{"id":42,"nodes":{}}\r\n'],
        [TOPOLOGY, b"broken\r\n"],
        [TOPOLOGY.replace(b'":1,', b'":true,')],
        [TOPOLOGY, NODE.replace(b"42", b"43")],
        [TOPOLOGY, TOPOLOGY.replace(b'":1,', b'":42,')],
    ],
)
def test_final_check_rejects_corrupt_or_unsolicited_replies_without_retry(stream, chunks):
    stream.fragments = list(chunks)
    with pytest.raises(DomainError):
        room.final_lamp_state(READER, POLICY, read)
    assert stream.closed and len(stream.sent) <= 2


@pytest.mark.parametrize(
    "method,node_id",
    [
        ("gateway_get.node", None),
        ("gateway_get.node", True),
        ("gateway_get.node", 102),
        ("gateway_get.topology", None),
        ("gateway_set.prop", 101),
    ],
)
def test_final_check_cannot_request_another_node_or_method(stream, method, node_id):
    stream.fragments = [TOPOLOGY]

    def native(reader, policy):
        reader.query("gateway_get.topology")
        reader.query(method, node_id)

    with pytest.raises(DomainError, match="gateway_unexpected_lamp_query"):
        room.final_lamp_state(READER, POLICY, native)
    assert stream.closed and len(stream.sent) == 1


def test_final_check_requires_both_replies(stream):
    stream.fragments = [TOPOLOGY]
    with pytest.raises(DomainError, match="gateway_incomplete_lamp_check"):
        room.final_lamp_state(READER, POLICY, lambda r, _: r.query("gateway_get.topology"))
    assert stream.closed


def test_final_check_limits_bytes_across_both_replies(stream, monkeypatch):
    monkeypatch.setattr(room, "MAX_RESPONSE_BYTES", len(TOPOLOGY) + len(NODE) - 1)
    stream.fragments = [TOPOLOGY, NODE]
    with pytest.raises(DomainError, match="gateway_response_too_large"):
        room.final_lamp_state(READER, POLICY, read)
    assert stream.closed


@pytest.mark.parametrize("deadline", ["expired", "receive"])
def test_final_check_shares_one_deadline_and_closes_on_timeout(stream, monkeypatch, deadline):
    clock = [10.0]
    monkeypatch.setattr(room, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    stream.fragments = [TOPOLOGY]

    def fail(size):
        raise TimeoutError

    def validate(reader, policy):
        reader.query("gateway_get.topology")
        if deadline == "expired":
            clock[0] += READER.timeout
        else:
            stream.recv = fail
        reader.query("gateway_get.node", policy.node_id)

    with pytest.raises(room.GatewayReadInterrupted, match="gateway_timeout"):
        room.final_lamp_state(READER, POLICY, validate)
    assert stream.closed and len(stream.sent) == (1 if deadline == "expired" else 2)
