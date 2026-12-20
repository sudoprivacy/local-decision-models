"""Explicit Yeelight replies and ordered inventory reads for installed and archived readers."""

import json
import socket
import time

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


def _ordered_room(reader, node_id, timeout):
    topology, nodes = request_replies(
        reader.host, reader.port,
        ({"id": 1, "method": "gateway_get.topology"},
         {"id": 2, "method": "gateway_get.node", "params": {"id": node_id}}),
        min(reader.timeout, timeout),
    )
    if topology.get("method") != "gateway_post.topology" or nodes.get("method") is not None:
        raise DomainError("gateway_unexpected_room_reply")
    return inventory_rows(topology, "nodes"), inventory_rows(nodes, "nodes")


def read_room_after_write(reader, *, node_id=0) -> tuple[list[dict], list[dict]]:
    """Read topology then node state, using two explicit replies from a fresh connection."""
    if type(node_id) is not int or node_id < 0:
        raise DomainError("gateway_invalid_node_id")
    if getattr(reader, "_try_ordered_room_reads", True):
        try:
            return _ordered_room(reader, node_id, 0.25)
        except DomainError as error:
            if error.code == "gateway_request_rejected":
                raise
            # Some gateways do not process two requests on the same connection.
            # Remaining polls on this reader use the original two explicit reads.
            reader._try_ordered_room_reads = False
    return reader.query("gateway_get.topology"), reader.query("gateway_get.node", node_id)


class LampReadback:
    """Present both explicit replies to the field driver's original single-node validator."""

    def __init__(self, reader, node_id, *, _window=None):
        if type(node_id) is not int or node_id <= 0:
            raise DomainError("gateway_invalid_node_id")
        self.node_id = node_id
        if _window is None:
            self.topology, self.nodes = read_room_after_write(reader, node_id=node_id)
        else:
            self.topology, self.nodes = _ordered_room(reader, node_id, _window)

    @classmethod
    def try_before(cls, reader, node_id, next_poll):
        """One optional paired read. Reserve time for the next normal check.

        Do not fall back to a second connection or change the reader's mode
        in this slot. An explicit refusal or invalid inventory still fails.
        """
        window = min(0.125, next_poll - time.monotonic() - 0.075)
        if window < 0.025 or not getattr(reader, "_try_ordered_room_reads", True):
            return None
        try:
            return cls(reader, node_id, _window=window)
        except GatewayReadInterrupted:
            return None

    def query(self, method, node_id=None):
        if method == "gateway_get.topology" and node_id is None:
            return self.topology
        if method == "gateway_get.node" and node_id == self.node_id:
            return self.nodes
        raise ValueError("Unexpected query for a single lamp readback")
