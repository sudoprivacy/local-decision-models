"""Explicit Yeelight replies and ordered inventory reads for installed and archived readers."""

import json
import secrets
import socket
import time
from contextlib import contextmanager

from .contracts import DomainError

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class GatewayReadInterrupted(DomainError):
    """Only a transport interruption, never a refusal or invalid response."""


def request_replies(host, port, requests, timeout, max_bytes=MAX_RESPONSE_BYTES):
    deadline = time.monotonic() + timeout
    replies = []
    request_ids = tuple(r["id"] for r in requests)
    packet = b"".join((json.dumps(r, allow_nan=False) + "\r\n").encode("utf-8") for r in requests)
    try:
        with socket.create_connection((host, port), timeout=timeout) as connection:
            connection.settimeout(max(0.001, deadline - time.monotonic()))
            connection.sendall(packet)
            buffered = b""
            received = 0
            while time.monotonic() < deadline:
                connection.settimeout(max(0.001, deadline - time.monotonic()))
                incoming = connection.recv(min(65536, max_bytes - received + 1))
                if not incoming:
                    raise GatewayReadInterrupted("gateway_connection_closed")
                received += len(incoming)
                if received > max_bytes:
                    raise DomainError("gateway_response_too_large")
                buffered += incoming
                while b"\r\n" in buffered:
                    line, buffered = buffered.split(b"\r\n", 1)
                    if not line:
                        continue
                    response = json.loads(line)
                    if not isinstance(response, dict):
                        raise DomainError("gateway_invalid_response")
                    if len(requests) > 1 and type(response.get("id")) is not int:
                        continue
                    reply_id = response.get("id")
                    if reply_id not in request_ids:
                        continue
                    # A property notification is never an explicit read result.
                    if len(requests) > 1 and response.get("method") == "gateway_post.prop":
                        continue
                    if "error" in response or response.get("result") not in (None, "ok"):
                        raise DomainError("gateway_request_rejected")
                    if reply_id != requests[len(replies)]["id"]:
                        continue
                    replies.append(response)
                    if len(replies) == len(requests):
                        return replies
    except TimeoutError:
        raise GatewayReadInterrupted("gateway_timeout") from None
    except OSError:
        raise GatewayReadInterrupted("gateway_protocol_or_connection_error") from None
    except (UnicodeError, ValueError):
        raise DomainError("gateway_protocol_or_connection_error") from None
    raise GatewayReadInterrupted("gateway_timeout")


def inventory_rows(response, field):
    rows = response.get(field)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise DomainError("gateway_invalid_inventory")
    return rows


def _room_requests(node_id, first):
    return ({"id": first, "method": "gateway_get.topology"},
            {"id": first + 1, "method": "gateway_get.node", "params": {"id": node_id}})


def _ordered_room(reader, node_id, timeout):
    replies = request_replies(reader.host, reader.port, _room_requests(node_id, 1), min(reader.timeout, timeout))
    return _room_rows(*replies)


def _room_rows(topology, nodes):
    if topology.get("method") != "gateway_post.topology" or nodes.get("method") is not None:
        raise DomainError("gateway_unexpected_room_reply")
    return inventory_rows(topology, "nodes"), inventory_rows(nodes, "nodes")


def read_room_after_write(reader, *, node_id=0, timing=None, session=None) -> tuple[list[dict], list[dict]]:
    """Require a new topology and node reply even when the transport is shared."""
    if type(node_id) is not int or node_id < 0:
        raise DomainError("gateway_invalid_node_id")
    if getattr(reader, "_try_ordered_room_reads", True):
        started = time.monotonic()
        span = "ordered_ms" if session is None else session.span
        try:
            if session is not None:
                return session.poll(reader, node_id, 0.25)
            return _ordered_room(reader, node_id, 0.25)
        except DomainError as error:
            # An interrupted stream may use the two original reads. A
            # mismatched reply, invalid state or refusal is never retried.
            if session is not None and not isinstance(error, GatewayReadInterrupted):
                raise
            if error.code == "gateway_request_rejected":
                raise
            # Some gateways do not process two requests on the same connection.
            # Remaining polls on this reader use the original two explicit reads.
            reader._try_ordered_room_reads = False
        finally:
            if timing is not None:
                timing[span] = round((time.monotonic() - started) * 1000)
    started = time.monotonic()
    topology = reader.query("gateway_get.topology")
    split = time.monotonic()
    nodes = reader.query("gateway_get.node", node_id)
    if timing is not None:
        timing["topology_ms"] = round((split - started) * 1000)
        timing["node_ms"] = round((time.monotonic() - split) * 1000)
    return topology, nodes


class _ReplyStream:
    def __init__(self, connection, deadline):
        self.connection = connection
        self.deadline = deadline
        self.buffered = b""
        self.remaining = MAX_RESPONSE_BYTES

    def _timeout(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise GatewayReadInterrupted("gateway_timeout")
        self.connection.settimeout(left)

    def _reply(self, request_id, *, batched=False):
        queued = 0 if batched else len(self.buffered)
        while True:
            self._timeout()
            if b"\r\n" not in self.buffered:
                chunk = self.connection.recv(min(65536, self.remaining + 1))
                if not chunk:
                    raise GatewayReadInterrupted("gateway_connection_closed")
                self.remaining -= len(chunk)
                if self.remaining < 0:
                    raise DomainError("gateway_response_too_large")
                self.buffered += chunk
                continue
            line, self.buffered = self.buffered.split(b"\r\n", 1)
            early = queued > 0
            queued -= len(line) + 2
            if not line:
                continue
            reply = json.loads(line)
            if not isinstance(reply, dict):
                raise DomainError("gateway_invalid_response")
            if reply.get("method") == "gateway_post.prop":
                continue
            if early or type(reply.get("id")) is not int or reply["id"] != request_id:
                raise DomainError("gateway_unexpected_room_reply")
            if "error" in reply or reply.get("result") not in (None, "ok"):
                raise DomainError("gateway_request_rejected")
            return reply


class _FinalLampCheck(_ReplyStream):
    """One fresh stream per final check. The native validator drives both queries."""

    def __init__(self, connection, deadline, node_id, *, preconnected=False):
        super().__init__(connection, deadline)
        self.node_id = node_id
        self.step = 0
        self.preconnected = preconnected

    def query(self, method, node_id=None):
        if self.step == 0 and method == "gateway_get.topology" and node_id is None:
            # Never accept a queued id=1 reply from before the verification.
            # Use disjoint ID ranges for the two newly issued requests.
            request = {"id": 32768 + secrets.randbelow(32768) if self.preconnected else 1, "method": method}
            expected = "gateway_post.topology"
        elif self.step == 1 and method == "gateway_get.node" and type(node_id) is int and node_id == self.node_id:
            # Assign the node request ID only after the native topology check.
            request = {"id": 2 + secrets.randbelow(32766 if self.preconnected else 65534),
                       "method": method, "params": {"id": node_id}}
            expected = None
        else:
            raise DomainError("gateway_unexpected_lamp_query")
        self._timeout()
        self.connection.sendall((json.dumps(request) + "\r\n").encode())
        reply = self._reply(request["id"])
        if reply.get("method") != expected:
            raise DomainError("gateway_unexpected_room_reply")
        rows = inventory_rows(reply, "nodes")
        self.step += 1
        return rows


def _check_stream(connection, deadline, policy, read_state, *, preconnected=False):
    check = _FinalLampCheck(connection, deadline, policy.node_id, preconnected=preconnected)
    state = read_state(check, policy)
    if check.step != 2:
        raise DomainError("gateway_incomplete_lamp_check")
    return state


@contextmanager
def reserve_lamp_connection(initial, pool):
    """Hand off one unused socket to the same independently verified endpoint."""
    endpoint = (initial.host, initial.port)
    started = time.monotonic()
    pending = pool.submit(socket.create_connection, endpoint, timeout=min(0.25, initial.timeout))
    used = False

    def claim(reader):
        nonlocal used
        if used or (reader.host, reader.port) != endpoint:
            raise DomainError("gateway_unexpected_lamp_endpoint")
        used = True
        connection = pending.result()
        if connection.getpeername() != endpoint:
            raise DomainError("gateway_unexpected_lamp_endpoint")
        if not 0 <= time.monotonic() - started <= 0.25:
            connection.close()
            return None
        claim.used_stream = True
        return connection, started + reader.timeout

    claim.used_stream = False
    try:
        yield claim
    finally:
        if not pending.cancel() and pending.exception() is None:
            pending.result().close()


@contextmanager
def reserve_lamp_stream(initial, pool):
    """Prepare only a handshake while the independent final identity check runs."""
    def verify(reader, policy, read_state):
        if type(policy.node_id) is not int or policy.node_id <= 0:
            raise DomainError("gateway_invalid_node_id")
        try:
            prepared = claim(reader)
            if prepared is not None:
                connection, deadline = prepared
                with connection:
                    verify.used_stream = True
                    return _check_stream(connection, deadline, policy, read_state, preconnected=True)
        except TimeoutError:
            raise GatewayReadInterrupted("gateway_timeout") from None
        except OSError:
            raise GatewayReadInterrupted("gateway_protocol_or_connection_error") from None
        except (UnicodeError, ValueError):
            raise DomainError("gateway_invalid_response") from None
        # No request has been sent. A late handshake cannot replace a fresh check.
        return final_lamp_state(reader, policy, read_state)

    verify.used_stream = False
    with reserve_lamp_connection(initial, pool) as claim:
        yield verify


def final_lamp_state(reader, policy, read_state):
    """Validate the room before asking for this node. Never retry a failed final check."""
    if type(policy.node_id) is not int or policy.node_id <= 0:
        raise DomainError("gateway_invalid_node_id")
    deadline = time.monotonic() + reader.timeout
    try:
        with socket.create_connection((reader.host, reader.port), timeout=reader.timeout) as connection:
            return _check_stream(connection, deadline, policy, read_state)
    except TimeoutError:
        raise GatewayReadInterrupted("gateway_timeout") from None
    except OSError:
        raise GatewayReadInterrupted("gateway_protocol_or_connection_error") from None
    except (UnicodeError, ValueError):
        raise DomainError("gateway_invalid_response") from None


class _ReadbackSession:
    """Pin a single reader and request sequence for one post-write observation window."""

    def __init__(self, reader, node_id):
        self.reader = reader
        self.endpoint = reader.host, reader.port
        self.node_id = node_id
        self.stream = None
        self.next_id = 1000 + secrets.randbelow(100_000_000)

    @property
    def span(self):
        return "reuse_ms" if self.stream is not None else "connect_poll_ms"

    def close(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            stream.connection.close()

    def poll(self, reader, node_id, timeout):
        return self._exchange(reader, node_id, timeout)

    def _exchange(self, reader, node_id, timeout, *, probe=None):
        if (reader is not self.reader or self.endpoint != (reader.host, reader.port)
                or type(node_id) is not int or node_id != self.node_id):
            self.close()
            raise DomainError("gateway_unexpected_lamp_endpoint")
        timeout = min(timeout, reader.timeout)
        deadline = time.monotonic() + timeout
        try:
            if self.stream is None:
                self.stream = _ReplyStream(socket.create_connection(self.endpoint, timeout=timeout), deadline)
            wire = self.stream
            wire.deadline = deadline
            wire.remaining = MAX_RESPONSE_BYTES - len(wire.buffered)
            # Even on the same socket, every explicit reply has its own ID.
            first = self.next_id
            packet = _room_requests(node_id, first)
            if probe is not None:
                packet = packet[1:]
            self.next_id += 2
            wire._timeout()
            wire.connection.sendall(b"".join((json.dumps(q) + "\r\n").encode() for q in packet))
            if probe is not None:
                reply = wire._reply(first + 1)
                if reply.get("method") is not None:
                    raise DomainError("gateway_unexpected_room_reply")
                return probe(inventory_rows(reply, "nodes"))
            topology = wire._reply(first)
            nodes = wire._reply(first + 1, batched=True)
            return _room_rows(topology, nodes)
        except TimeoutError:
            self.close()
            raise GatewayReadInterrupted("gateway_timeout") from None
        except OSError:
            self.close()
            raise GatewayReadInterrupted("gateway_protocol_or_connection_error") from None
        except (ValueError, UnicodeError):
            self.close()
            raise DomainError("gateway_invalid_response") from None
        except DomainError:
            self.close()
            raise


class GroupFinalSession(_ReadbackSession):
    """One live, ordered check after reserving a group with a signed initial sample."""

    def __init__(self, reader):
        super().__init__(reader, 0)
        self.unused = True

    def sample(self, reader, *, initial):
        if initial is not False or not self.unused:
            raise DomainError("gateway_unexpected_preflight")
        self.unused = False
        return self.poll(reader, 0, reader.timeout)


class GroupPreflightSession(_ReadbackSession):
    """Two independent room samples on one connection, closed before the write."""

    def __init__(self, reader):
        super().__init__(reader, 0)
        self.initial = True

    def sample(self, reader, *, initial):
        if type(initial) is not bool or initial is not self.initial or (not initial and self.stream is None):
            raise DomainError("gateway_unexpected_preflight")
        # Choose the second pair only after reservations. The disjoint ranges
        # also reject a previous pair or its predictable sequential successor.
        if not initial:
            self.next_id = 110_000_000 + secrets.randbelow(90_000_000)
        self.initial = None
        # Never use the after-write compatibility retry to authorize a write.
        rows = self.poll(reader, 0, reader.timeout)
        if initial:
            self.initial = False
        return rows


class GroupReadbackSession(_ReadbackSession):
    """Requery topology and every node on each group check, even over a reused socket."""

    def __init__(self, reader):
        super().__init__(reader, 0)


class GroupHintSession(GroupReadbackSession):
    """Only an unchanged node set can suppress an intermediate group poll.

    Bind the reference to this packet's last complete, validated readback.
    No previous topology or lamp readings are returned by a probe.
    """

    def __init__(self, reader, targets):
        super().__init__(reader)
        self.targets = tuple(targets)
        if (len(self.targets) < 2 or any(type(i) is not int or i <= 0 for i in self.targets)
                or len(set(self.targets)) != len(self.targets)):
            raise ValueError("Expected distinct group nodes")
        self._reference = None

    def close(self):
        self._reference = None
        super().close()

    def poll(self, reader, node_id, timeout):
        self._reference = None
        return super().poll(reader, node_id, timeout)

    def _members(self, nodes):
        return tuple(LampReadbackSession._fingerprint([n for n in nodes if n.get("id") == i], i)
                     for i in self.targets)

    def remember(self, nodes):
        if self.stream is not None:
            self._reference = self._members(nodes)

    @property
    def can_probe(self):
        return self.stream is not None and self._reference is not None

    def unchanged(self, reader, timeout):
        if not self.can_probe:
            raise DomainError("gateway_no_lamp_reference")
        same = self._exchange(reader, 0, timeout, probe=lambda nodes: self._members(nodes) == self._reference)
        if not same:
            self._reference = None
        return same


class LampReadbackSession(_ReadbackSession):
    """Keep a socket only for the explicit checks following one lamp ACK."""

    def __init__(self, reader, node_id, *, verified_nodes=None):
        if type(node_id) is not int or node_id <= 0:
            raise DomainError("gateway_invalid_node_id")
        super().__init__(reader, node_id)
        # The first negative hint may compare only against this write's
        # last live, fully validated node. Never seed from a web snapshot.
        self._unchanged = None if verified_nodes is None else self._fingerprint(verified_nodes, node_id)

    def close(self):
        self._unchanged = None
        super().close()

    @staticmethod
    def _fingerprint(nodes, node_id):
        # Compare the entire reply for one node, including online status,
        # type, name and all parameters. JSON keeps booleans distinct from 0/1.
        if len(nodes) != 1 or type(nodes[0].get("id")) is not int or nodes[0]["id"] != node_id:
            raise DomainError("gateway_unexpected_lamp_node")
        node = nodes[0]
        params = node.get("params")
        if (type(node.get("pt")) is not int or node["pt"] != 3 or node.get("o") is not True
                or type(node.get("nt", 2)) is not int or node.get("nt", 2) != 2
                or not isinstance(params, dict) or type(params.get("p")) is not bool
                or type(params.get("l")) is not int or type(params.get("ct")) is not int):
            raise DomainError("gateway_invalid_lamp_probe")
        return json.dumps(node, sort_keys=True, allow_nan=False, separators=(",", ":"))

    def remember_unchanged(self, nodes):
        # Only called after the native validator accepted a full pair which
        # still matched the old state. No hint can ever establish a reference.
        if self.stream is not None:
            self._unchanged = self._fingerprint(nodes, self.node_id)

    @property
    def can_probe(self):
        return self._unchanged is not None

    def unchanged(self, reader, node_id, timeout):
        """A negative hint can only defer work. Never return a new lamp state."""
        if not self.can_probe:
            raise DomainError("gateway_no_lamp_reference")
        return self._exchange(reader, node_id, timeout,
                              probe=lambda nodes: self._fingerprint(nodes, node_id) == self._unchanged)

    def poll(self, reader, node_id, timeout):
        self._unchanged = None
        return super().poll(reader, node_id, timeout)


class LampReadback:
    """Present both explicit replies to the field driver's original single-node validator."""

    def __init__(self, reader, node_id, *, _window=None, session=None):
        if type(node_id) is not int or node_id <= 0:
            raise DomainError("gateway_invalid_node_id")
        self.node_id = node_id
        self.timing = {}
        if _window is None:
            self.topology, self.nodes = read_room_after_write(
                reader, node_id=node_id, timing=self.timing, session=session,
            )
        else:
            started = time.monotonic()
            span = "ordered_ms" if session is None else session.span
            if session is None:
                self.topology, self.nodes = _ordered_room(reader, node_id, _window)
            else:
                self.topology, self.nodes = session.poll(reader, node_id, _window)
            self.timing[span] = round((time.monotonic() - started) * 1000)

    @classmethod
    def try_before(cls, reader, node_id, next_poll, *, session=None):
        """One optional paired read. Reserve time for the next normal check.

        Do not fall back to a second connection or change the reader's mode
        in this slot. An explicit refusal or invalid inventory still fails.
        """
        window = min(0.125, next_poll - time.monotonic() - 0.075)
        if window < 0.025 or not getattr(reader, "_try_ordered_room_reads", True):
            return None
        try:
            return cls(reader, node_id, _window=window, session=session)
        except GatewayReadInterrupted:
            return None

    def query(self, method, node_id=None):
        if method == "gateway_get.topology" and node_id is None:
            return self.topology
        if method == "gateway_get.node" and node_id == self.node_id:
            return self.nodes
        raise ValueError("Unexpected query for a single lamp readback")
