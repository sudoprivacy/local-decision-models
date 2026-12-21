"""Explicit offline timing comparison for the opt-in lamp readback slot.

Run with pytest -s against the reviewed field fixture. Each case uses its own
loopback gateway, synthetic signed input, and isolated ledger. Timing numbers
are observations, not absolute deadlines or evidence of physical latency.
"""

import contextlib
import json
import sqlite3
import time
from pathlib import Path

import pytest
from test_absolute_lamp_field import baseline_bridge, baseline_request, office, post_power  # noqa: F401


@pytest.mark.parametrize("lag,stall", [(1.075, False), (1.820, False), (1.075, True)])
def test_delay(baseline_bridge, tmp_path, monkeypatch, lag, stall):  # noqa: F811
    import field_cli

    server, cfg, gateway, events = baseline_bridge
    marker = tmp_path / "lamp-readback-slot.txt"
    original = gateway.respond
    stamp = None
    reads = 0

    def answer(req):
        nonlocal stamp, reads
        reply = original(req)
        if req["method"] == "gateway_set.prop":
            stamp = time.perf_counter()
            reads = 0
        elif req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            reads += 1
            if time.perf_counter() - stamp < lag:
                reply["nodes"][0]["params"]["p"] = not goal
            if stall and reads == 4:
                time.sleep(.32)
        return reply

    monkeypatch.setattr(gateway, "respond", answer)
    # Alternate which schedule goes first and exercise both directions on each.
    for n, (candidate, goal) in enumerate([(False, True), (True, False), (True, True), (False, False)]):
        marker.write_bytes(f"early-midpoint-v1 {field_cli.registration_scope(cfg)} 101".encode() if candidate else b"")
        body, _ = baseline_request(cfg, gateway, f"{n}-probe", goal)
        events.clear()
        start = time.perf_counter()
        status, ack, receipt = post_power(server, body)
        total = round((time.perf_counter() - start) * 1000)
        assert (status, ack, receipt["executed"], receipt["gateway_ack"], receipt["power_after"]) == (
            200, "1", True, True, goal
        )
        assert gateway.mock_commands_sent == n + 1
        assert [method for method, _ in events[:3]] == [
            "gateway_get.topology", "gateway_get.node", "gateway_set.prop"
        ]
        with contextlib.closing(sqlite3.connect(Path(cfg["ledger"]))) as db:
            rows = json.loads(db.execute("SELECT samples FROM field_readbacks ORDER BY rowid DESC LIMIT 1").fetchone()[0])
        assert rows[-1]["power"] is goal
        print("READBACK", json.dumps(dict(
            lag=lag, stall=stall, candidate=candidate, goal=goal, elapsed=total,
            ack_to_new=rows[-1]["elapsed_ms"] - rows[2]["elapsed_ms"], queries=len(events) - 3,
            midpoint=any(x.get("early_midpoint") for x in rows), missed=rows[2].get("missed_probe_ms", []),
        )))
