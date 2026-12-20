"""Report timing aggregates for the site's single-lamp absolute-power readbacks."""

import argparse
import json
import math
import sqlite3
from bisect import bisect_right
from contextlib import closing
from pathlib import Path
from statistics import median

# Midpoints between the office worker's early polling slots. Group by
# actual start, not completion: a slow stale reply can span multiple slots.
POLL_STARTS_MS = (0, 50, 175, 375, 625, 875, 1125, 1375, 1625, 1875)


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
        if i == 0 and row.get("event") == "signed_baseline":
            if type(row.get("power")) is not bool or "read_ms" in row:
                return None
            duration = row.get("verify_ms")
        elif i == 2:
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


def _read_costs(values):
    stats = _timings(values)
    if stats is None:
        return None
    return {
        **stats,
        "max": max(values),
        "at_least_500_ms": sum(v >= 500 for v in values),
        "at_least_1000_ms": sum(v >= 1000 for v in values),
    }


def _poll_windows():
    return [
        {"start_ms": start, "reads": 0, "first_new_power": 0, "busy_ms": 0}
        for start in POLL_STARTS_MS
    ]


def summarize(samples):
    """Measure one process clock. Never infer light output or execution from the ACK."""
    exchange, before, changed, last_old, reads, gap = [], [], [], [], [], []
    initial, recheck, poll, verify = [], [], [], []
    paired_reads = []
    groups = {name: _poll_windows() for name in ("live_initial", "signed_baseline")}
    active, waiting = [], []
    windows = _poll_windows()
    skipped = 0
    for raw in samples:
        rows = _sample(raw)
        if rows is None:
            skipped += 1
            continue
        ack = rows[2]
        if rows[0]["event"] == "signed_baseline":
            verify.append(rows[0]["verify_ms"])
            group = groups["signed_baseline"]
        else:
            initial.append(rows[0]["read_ms"])
            paired_reads.append(rows[0]["read_ms"] + rows[1]["read_ms"])
            group = groups["live_initial"]
        recheck.append(rows[1]["read_ms"])
        # Per-read costs include every recorded poll. Do not charge the wait
        # between polls to the gateway or count it as part of a single read.
        poll.extend(row["read_ms"] for row in rows[3:])
        exchange.append(ack["exchange_ms"])
        before.append(ack["elapsed_ms"] - ack["exchange_ms"])
        stale = busy = end = 0
        for n, row in enumerate(rows[3:], 1):
            end = row["elapsed_ms"] - ack["elapsed_ms"]
            # Historical traces can overlap by 1 ms due to clock rounding.
            start = max(0, end - row["read_ms"])
            index = bisect_right(POLL_STARTS_MS, start) - 1
            new_power = row["power"] != rows[0]["power"]
            for window in (windows[index], group[index]):
                window["reads"] += 1
                window["busy_ms"] += row["read_ms"]
                window["first_new_power"] += int(new_power)
            busy += row["read_ms"]
            if new_power:
                changed.append(end)
                reads.append(n)
                gap.append(end - stale)
                break
            stale = end
        last_old.append(stale)
        if len(rows) > 3:
            active.append(busy)
            waiting.append(max(0, end - busy))
    return {
        "excluded": skipped,
        "acknowledged": len(exchange),
        "no_power_change_observed": len(exchange) - len(changed),
        "field_start_to_send_ms": _timings(before),
        "initial_read_ms": _read_costs(initial),
        "pre_send_recheck_ms": _read_costs(recheck),
        # A signed initial sample was read earlier by the employee plugin.
        # Never count its verification as field I/O or pair two different turns.
        "baseline_verify_ms": _timings(verify),
        "both_pre_write_reads_ms": _read_costs(paired_reads),
        "post_ack_read_ms": _read_costs(poll),
        # Include unchanged trials up to their last poll. Exclude late
        # verification reads after a change and ACKs without any readback.
        "through_first_change_or_last_poll": {
            "read_ms_per_write": _timings(active),
            "other_ms_per_write": _timings(waiting),
            "by_poll_start_after_ack": windows,
            "by_initial_source": groups,
        },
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
