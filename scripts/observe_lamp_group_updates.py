"""Time Yeelight status pushes against completed group writes using read-only connections."""

import argparse
import json
import select
import socket
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

MAX_FRAME = 2 * 1024 * 1024


def received_frames(buffer, incoming):
    buffer.extend(incoming)
    while True:
        end = buffer.find(b"\r\n")
        if end < 0:
            if len(buffer) > MAX_FRAME:
                raise ValueError("Oversized partial gateway frame")
            return
        if end > MAX_FRAME:
            raise ValueError("Oversized gateway frame")
        line = bytes(buffer[:end])
        del buffer[:end + 2]
        if line:
            frame = json.loads(line)
            if not isinstance(frame, dict):
                raise ValueError("Expected gateway frame object")
            yield frame


def power_updates(frame, slots):
    if frame.get("method") != "gateway_post.prop":
        return {}
    updates = {}
    for row in frame.get("nodes", []):
        if not isinstance(row, dict) or row.get("nt") != 2:
            continue
        if type(row.get("id")) is not int or row["id"] not in slots:
            continue
        params = row.get("params")
        if isinstance(params, dict) and type(params.get("p")) is bool:
            slot = slots[row["id"]]
            if slot in updates:
                raise ValueError("Duplicate member in gateway push")
            updates[slot] = params["p"]
    return updates


def observe(config, ledger, duration, *, emit):
    from site_lamp_status import observe_devices, registered_gateway_reader

    from ldm.site_approval import approval_active

    if not approval_active(config) or not 10 <= duration <= 600:
        raise ValueError("Inactive registration or invalid observation window")
    lamps = [r for r in config["read_nodes"] if r["product_type"] == 3]
    slots = {r["node_id"]: i for i, r in enumerate(lamps)}
    if len(slots) != len(lamps) or not 2 <= len(lamps) <= 13:
        raise ValueError("Expected distinct registered room lamps")
    reader = registered_gateway_reader(config)
    start = time.monotonic()

    def now():
        return round((time.monotonic() - start) * 1000)

    def snapshot():
        rows = {r["label"]: r for r in observe_devices(config, reader=reader)["devices"]}
        states = []
        for lamp in lamps:
            row = rows[lamp["label"]]
            state = row["state"]
            if row["online"] is not True or type(state.get("power")) is not bool:
                raise ValueError("Missing fresh online lamp state")
            states.append((state["power"], state["brightness_percent"], state["color_temperature_kelvin"]))
        return states

    baseline = snapshot()

    def verify(goal):
        begin = now()
        after = snapshot()
        return dict(goal=goal, started=begin, ended=now(),
                    power_match=all(r[0] is goal for r in after),
                    other_fields_match=all(x[1:] == y[1:] for x, y in zip(baseline, after, strict=True)))

    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.05)) as db:
        db.execute("PRAGMA query_only=ON")
        anchor = db.execute("SELECT coalesce(max(rowid),0) FROM lamp_power_groups").fetchone()[0]
        version = None
        stages = {}
        powers = {}
        was_complete = None
        checks = []
        end_after = None
        packet_count = 0
        with socket.create_connection((reader.host, reader.port), timeout=reader.timeout) as connection, \
                ThreadPoolExecutor(max_workers=1) as pool:
            connection.sendall(b'{"id":1,"method":"gateway_get.topology"}\r\n')
            buffer = bytearray()
            deadline = start + duration
            emit("listening", now(), dict(lamps=len(lamps), baseline=[r[0] for r in baseline]))
            while time.monotonic() < deadline and (end_after is None or time.monotonic() < end_after):
                if not approval_active(config):
                    break
                readable, _, _ = select.select([connection], [], [], 0.035)
                if readable:
                    incoming = connection.recv(65536)
                    if not incoming:
                        emit("closed", now(), {})
                        break
                    for frame in received_frames(buffer, incoming):
                        if frame.get("method") == "gateway_post.topology":
                            rows = frame.get("nodes", [])
                            intact = all(sum(n.get("nt") == 2 and n.get("id") == r["node_id"]
                                             and n.get("roomid") == r["room_id"] for n in rows) == 1 for r in lamps)
                            emit("topology", now(), {"matched": intact})
                            if not intact:
                                return
                        updates = power_updates(frame, slots)
                        if updates:
                            packet_count += 1
                            changed = {n: p for n, p in updates.items() if powers.get(n) is not p}
                            powers.update(updates)
                            if changed:
                                emit("push", now(), {"changed": changed, "known": len(powers)})
                            uniform = (next(iter(powers.values())) if len(powers) == len(lamps)
                                       and len(set(powers.values())) == 1 else None)
                            if uniform is not None and uniform is not was_complete and len(checks) < 5:
                                checks.append(pool.submit(verify, uniform))
                            was_complete = uniform
                try:
                    new_version = db.execute("PRAGMA data_version").fetchone()[0]
                    if new_version != version:
                        rows = db.execute("SELECT rowid,receipt FROM lamp_power_groups WHERE rowid>? ORDER BY rowid",
                                          (anchor,)).fetchall()
                        version = new_version
                        for index, (row_id, raw) in enumerate(rows):
                            phase = "reserved" if raw is None else "final"
                            if stages.get(row_id) != phase:
                                info = {"number": index + 1}
                                if raw:
                                    receipt = json.loads(raw)
                                    info.update(status=receipt["status"], ack=receipt["packet_acknowledged"],
                                                count=len(receipt["members"]), timing=receipt["timing"])
                                emit(phase, now(), info)
                                stages[row_id] = phase
                        if len(stages) >= 2 and all(value == "final" for value in stages.values()) and end_after is None:
                            end_after = time.monotonic() + 4
                except sqlite3.OperationalError as exc:
                    if getattr(exc, "sqlite_errorcode", None) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                        raise
            for check in checks:
                emit("fresh_read", now(), check.result())
            emit("done", now(), {"push_packets": packet_count, "groups": len(stages)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--seconds", type=int, default=240)
    args = parser.parse_args()
    observe(json.loads(args.status.read_bytes()), args.ledger, args.seconds,
            emit=lambda kind, ms, data: print(json.dumps({"kind": kind, "ms": ms, **data}), flush=True))
