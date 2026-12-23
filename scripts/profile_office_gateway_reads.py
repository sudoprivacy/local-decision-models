"""Bounded timing for an isolated, read-only gateway diagnostic process.

The caller supplies the reader returned by the installed registration monitor.
Use only in a dedicated process. No service config, payloads or device IDs are
logged. Timing starts at socket creation, outside address/identity discovery.
"""

import json
import socket
import time
from contextlib import contextmanager
from unittest.mock import patch

from ldm import yeelight_room


def _elapsed(start):
    return round((time.perf_counter() - start) * 1000, 3)


def _method(packet):
    lines = packet.split(b"\r\n")
    if len(lines) != 2 or lines[1]:
        raise ValueError("expected a single inventory request")
    request = json.loads(lines[0])
    if not isinstance(request, dict) or type(request.get("id")) is not int:
        raise ValueError("invalid inventory request")
    if json.dumps(request).encode() != lines[0]:
        raise ValueError("unexpected inventory encoding")
    number = request["id"]
    if request == {"id": number, "method": "gateway_get.topology"}:
        return "topology"
    if (request == {"id": number, "method": "gateway_get.node", "params": {"id": 0}}
            and type(request["params"]["id"]) is int):
        return "nodes"
    raise ValueError("only inventory queries are allowed")


class _ReadSocket:
    def __init__(self, connection, record):
        self.connection = connection
        self.record = record
        self.exchange = None
        self.sent = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.connection.close()

    def settimeout(self, timeout):
        self.connection.settimeout(timeout)

    def sendall(self, packet):
        method = _method(packet)
        exchanges = self.record["queries"]
        if exchanges and (len(exchanges) != 1 or exchanges[0]["kind"] != "topology" or method != "nodes"):
            raise ValueError("unexpected query sequence")
        self.exchange = {"kind": method, "chunks": 0, "bytes": 0}
        exchanges.append(self.exchange)
        started = time.perf_counter()
        try:
            self.connection.sendall(packet)
        finally:
            self.exchange["send"] = _elapsed(started)
        self.sent = time.perf_counter()

    def recv(self, size):
        if self.sent is None:
            raise ValueError("missing request")
        q = self.exchange
        try:
            data = self.connection.recv(size)
        except OSError:
            q["interrupted"] = _elapsed(self.sent)
            raise
        if data:
            elapsed = _elapsed(self.sent)
            q.setdefault("first", elapsed)
            q["last"] = elapsed
            q["chunks"] += 1
            q["bytes"] += len(data)
        else:
            q["eof"] = _elapsed(self.sent)
        return data


class _Transport:
    def __init__(self, reader):
        self.endpoint = reader.host, reader.port
        self.records = []

    def create_connection(self, address, timeout):
        if address != self.endpoint:
            raise ValueError("registration endpoint changed")
        row = {"queries": []}
        self.records.append(row)
        started = time.perf_counter()
        try:
            connection = socket.create_connection(address, timeout=timeout)
        finally:
            row["connect"] = _elapsed(started)
        return _ReadSocket(connection, row)


@contextmanager
def measure(reader):
    """Instrument only the protocol module in a one-shot isolated worker.

    Run the normal reader and its validators. Output per-connection timings in
    milliseconds, including failed attempts. A chunk is a recv, not a TCP segment.
    """
    if yeelight_room.socket is not socket:
        raise RuntimeError("overlapping measurements")
    transport = _Transport(reader)
    with patch.object(yeelight_room, "socket", transport):
        yield transport.records


def ordered_inventory(reader, config):
    """Exercise the two ordered queries without creating a reservation or a write."""
    from site_lamp_status import named_lamp_rows

    def validate(check):
        topology = check.query("gateway_get.topology")
        target = [row for row in topology if row.get("nt") == 2 and row.get("id") == config["node_id"]]
        if len(target) != 1 or target[0].get("roomid") != config["room_id"]:
            raise ValueError("missing or changed room")
        nodes = check.query("gateway_get.node", 0)
        return named_lamp_rows(config, topology, nodes)["lamps"]

    started = time.monotonic()
    with yeelight_room.socket.create_connection((reader.host, reader.port), timeout=reader.timeout) as wire:
        # Same disjoint ID ranges as the preconnected final check. The full
        # handshake is recorded separately so it need not be counted as a query.
        stream = yeelight_room._FinalLampCheck(wire, started + reader.timeout, 0, preconnected=True)
        return validate(stream)
