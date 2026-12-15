"""Explicit Yeelight replies and ordered inventory reads for installed and archived readers."""

import json
import socket
import time

from .contracts import DomainError

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def request_replies(host, port, requests, timeout, max_bytes=MAX_RESPONSE_BYTES):
    deadline = time.monotonic() + timeout
    replies = []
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
                    raise DomainError("gateway_connection_closed")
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
                    if response.get("id") != requests[len(replies)]["id"]:
                        continue
                    # The topology query also subscribes this socket to property reports.
                    # Only explicit replies can satisfy the two inventory requests.
                    if len(requests) > 1 and response.get("method") == "gateway_post.prop":
                        continue
                    if "error" in response or response.get("result") not in (None, "ok"):
                        raise DomainError("gateway_request_rejected")
                    replies.append(response)
                    if len(replies) == len(requests):
                        return replies
    except TimeoutError:
        raise DomainError("gateway_timeout") from None
    except (OSError, UnicodeError, ValueError):
        raise DomainError("gateway_protocol_or_connection_error") from None
    raise DomainError("gateway_timeout")


def inventory_rows(response, field):
    rows = response.get(field)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise DomainError("gateway_invalid_inventory")
    return rows


def read_room_after_write(reader) -> tuple[list[dict], list[dict]]:
    """Read topology then node state, using two explicit replies from a fresh connection."""
    if getattr(reader, "_try_ordered_room_reads", True):
        try:
            topology, nodes = request_replies(
                reader.host, reader.port,
                ({"id": 1, "method": "gateway_get.topology"},
                 {"id": 2, "method": "gateway_get.node", "params": {"id": 0}}),
                min(reader.timeout, 0.25),
            )
            if topology.get("method") != "gateway_post.topology" or nodes.get("method") is not None:
                raise DomainError("gateway_unexpected_room_reply")
            return inventory_rows(topology, "nodes"), inventory_rows(nodes, "nodes")
        except DomainError as error:
            if error.code == "gateway_request_rejected":
                raise
            # Some gateways do not process two requests on the same connection.
            # Remaining polls on this reader use the original two explicit reads.
            reader._try_ordered_room_reads = False
    return reader.query("gateway_get.topology"), reader.query("gateway_get.node")
