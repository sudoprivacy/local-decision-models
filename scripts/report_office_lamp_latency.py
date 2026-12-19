"""Report timing aggregates for the site's single-lamp absolute-power readbacks."""

import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import median


def _sample(raw):
    try:
        rows = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(rows, list) or not 3 <= len(rows) <= 25:
        return None
    previous = 0
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None
        elapsed = row.get("elapsed_ms")
        if type(elapsed) is not int or elapsed < previous:
            return None
        if i == 2:
            if row.get("event") != "write_reply" or row.get("ack") is not True:
                return None
            duration = row.get("exchange_ms")
        else:
            if row.get("event") != "read" or type(row.get("power")) is not bool:
                return None
            duration = row.get("read_ms")
        # The start and duration are rounded separately to the nearest millisecond.
        if type(duration) is not int or not 0 <= duration <= elapsed - previous + 1:
            return None
        previous = elapsed
    if rows[0]["power"] != rows[1]["power"]:
        return None
    return rows


def _timings(values):
    if not values:
        return None
    values = sorted(values)
    return {"n": len(values), "median": median(values), "p90": values[math.ceil(.9 * len(values)) - 1]}


def summarize(samples):
    """Measure one process clock. Never infer light output or execution from the ACK."""
    exchange, before, changed, last_old, reads, gap = [], [], [], [], [], []
    skipped = 0
    for raw in samples:
        rows = _sample(raw)
        if rows is None:
            skipped += 1
            continue
        ack = rows[2]
        exchange.append(ack["exchange_ms"])
        before.append(ack["elapsed_ms"] - ack["exchange_ms"])
        stale = 0
        for n, row in enumerate(rows[3:], 1):
            end = row["elapsed_ms"] - ack["elapsed_ms"]
            if row["power"] != rows[0]["power"]:
                changed.append(end)
                reads.append(n)
                gap.append(end - stale)
                break
            stale = end
        last_old.append(stale)
    return {
        "excluded": skipped,
        "acknowledged": len(exchange),
        "no_power_change_observed": len(exchange) - len(changed),
        "field_start_to_send_ms": _timings(before),
        "gateway_exchange_ms": _timings(exchange),
        "ack_to_first_changed_read_ms": _timings(changed),
        "reads_to_change": _timings(reads),
        "last_old_or_ack_to_changed_read_ms": _timings(gap),
        "old_power_still_returned_at_or_after_ms": {
            str(ms): sum(t >= ms for t in last_old) for ms in (500, 1000, 2000, 3000, 4000)
        },
    }


def report(ledger):
    with closing(sqlite3.connect(ledger.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        cursor = db.execute("SELECT samples FROM field_readbacks WHERE action='set-power'")
        return summarize(raw for (raw,) in cursor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True, type=Path)
    print(json.dumps(report(parser.parse_args().ledger), indent=2))
