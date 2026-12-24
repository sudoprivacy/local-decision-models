"""Report timing aggregates for the site's single-lamp absolute-power readbacks."""

import argparse
import json
import math
import sqlite3
from bisect import bisect_right
from contextlib import closing
from pathlib import Path
from statistics import median
from typing import NamedTuple

# Midpoints between the office worker's early polling slots. Group by
# actual start, not completion: a slow stale reply can span multiple slots.
POLL_STARTS_MS = (0, 50, 175, 375, 625, 875, 1125, 1375, 1625, 1875)


def _sample(raw):
    try:
        rows = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(rows, list) or not 3 <= len(rows) <= 33:
        return None
    # Only signed power can include the four optional midpoints and three late checks.
    if len(rows) >= 26 and (not isinstance(rows[0], dict) or rows[0].get("event") != "signed_baseline"):
        return None
    previous = 0
    late_slots = []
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
            misses = row.get("missed_probe_ms", [])
            if (not isinstance(misses, list) or len(misses) > 8
                    or any(type(v) is not int or v < 0 for v in misses)
                    or (misses and rows[0]["event"] != "signed_baseline")):
                return None
        else:
            if row.get("event") != "read" or type(row.get("power")) is not bool:
                return None
            duration = row.get("read_ms")
        hint = isinstance(row.get("readback_ms"), dict) and "unchanged_ms" in row["readback_ms"]
        if "late_slot_ms" in row:
            slot = row["late_slot_ms"]
            if (i < 3 or rows[0]["event"] != "signed_baseline" or type(slot) is not int
                    or slot not in (1125, 1375, 1625, 2375, 2625, 2875, 3125)
                    or (late_slots and slot <= late_slots[-1])
                    or not (hint or type(row.get("probe_ms")) is int)):
                return None
            late_slots.append(slot)
        if "prewrite_reference" in row and (i != 3 or not hint or row["prewrite_reference"] is not True):
            return None
        if i > 2 and hint:
            if (rows[0]["event"] != "signed_baseline" or row["power"] is not rows[0]["power"]
                    or (i == 3 and (row.get("prewrite_reference") is not True or rows[1].get("ordered_stream") is not True))
                    or set(row["readback_ms"]) != {"unchanged_ms"}):
                return None
        # The start and duration are rounded separately to the nearest millisecond.
        if type(duration) is not int or not 0 <= duration <= elapsed - previous + 1:
            return None
        previous = elapsed
    if len(rows) - len(late_slots) > 26 or rows[0]["power"] != rows[1]["power"]:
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


class _Change(NamedTuple):
    recheck: int
    exchange: int
    elapsed: int
    delay: int
    polling: int
    last_old_start: int | None


def _change_costs(turns, acknowledged):
    """Pair costs within a write. The lamp clock excludes chat and model work."""
    return {
        "acknowledged": acknowledged,
        "no_power_change_observed": acknowledged - len(turns),
        "pre_send_recheck_ms": _timings([t.recheck for t in turns]),
        "gateway_exchange_ms": _timings([t.exchange for t in turns]),
        "field_start_to_change_ms": _timings([t.elapsed for t in turns]),
        "ack_to_change_ms": _timings([t.delay for t in turns]),
        # Start times avoid mistaking a slow reply for a late status update.
        # An immediate change has no stale poll and no such timing sample.
        "last_old_poll_start_ms": _timings([
            t.last_old_start for t in turns if t.last_old_start is not None
        ]),
        "old_poll_started_at_or_after_ms": {
            str(ms): sum(t.last_old_start is not None and t.last_old_start >= ms for t in turns)
            for ms in (500, 1000, 2000, 3000)
        },
        "poll_ms": _timings([t.polling for t in turns]),
        "outside_polls_ms": _timings([max(0, t.delay - t.polling) for t in turns]),
        # Pair before taking medians. Omit undefined ratios and the rare
        # overrun from independently rounded start and duration values.
        "recheck_fraction_of_field_time": _timings([
            t.recheck / t.elapsed for t in turns if t.elapsed > 0 and t.recheck <= t.elapsed
        ]),
        "poll_fraction_of_ack_to_change": _timings([
            t.polling / t.delay for t in turns if t.delay > 0 and t.polling <= t.delay
        ]),
    }


def _readback_costs(polls):
    """Separate actual read paths. Never infer a retry from an old sample's duration."""
    ordered, split = ("ordered_ms",), ("topology_ms", "node_ms")
    paths = {"ordered": ordered, "fallback": ordered + split, "separate": split}
    for path, metric in (("connect_poll", "connect_poll_ms"), ("reuse", "reuse_ms")):
        paths[path] = (metric,)
        paths[path + "_fallback"] = (metric, *split)
    paths["unchanged"] = ("unchanged_ms",)
    values = {name: {k: [] for k in (*keys, "read_ms")} for name, keys in paths.items()}
    unknown = 0
    for duration, timing in polls:
        if not isinstance(timing, dict):
            unknown += 1
            continue
        path = next((name for name, keys in paths.items() if timing.keys() == set(keys)), None)
        # Independent rounding of the inner spans and total may differ slightly.
        if (not path or any(type(v) is not int or v < 0 for v in timing.values())
                or sum(timing.values()) > duration + 2):
            unknown += 1
            continue
        for key in paths[path]:
            values[path][key].append(timing[key])
        values[path]["read_ms"].append(duration)
    return {
        "unclassified": unknown,
        **{name: {k: _read_costs(v) for k, v in group.items()} for name, group in values.items()},
    }


def completed_queries(polls):
    """Count logical requests in completed response paths, never TCP packets or blind retries."""
    pairs = hints = hinted_pairs = unknown = 0
    for row in polls:
        timing = row.get("readback_ms")
        probe = row.get("probe_ms", 0)
        if (not isinstance(timing, dict) or type(probe) is not int or probe < 0
                or any(type(ms) is not int or ms < 0 for ms in timing.values())
                or sum(timing.values()) + probe > row["read_ms"] + 2):
            unknown += 1
            continue
        if set(timing) == {"unchanged_ms"} and "probe_ms" not in row:
            hints += 1
        elif set(timing) in ({"ordered_ms"}, {"reuse_ms"}, {"connect_poll_ms"}, {"topology_ms", "node_ms"}):
            pairs += 1
            hinted_pairs += int("probe_ms" in row)
        else:
            # A disrupted pair followed by separate reads has an unknown
            # number of requests which made it to the gateway.
            unknown += 1
    return {
        "counted_polls": pairs + hints,
        "unclassified_or_fallback_polls": unknown,
        "target_only_polls": hints,
        "pairs_after_probe": hinted_pairs,
        "topology_requests": pairs,
        "node_requests": pairs + hints + hinted_pairs,
        "logical_requests": 2 * pairs + hints + hinted_pairs,
        "two_requests_per_counted_poll": 2 * (pairs + hints),
    }


_WIRE_PHASES = ("setup", "connect", "send", "first_receive", "finish")


def _transport_costs(replies):
    """Keep old traces and incomplete timing evidence out of per-phase statistics."""
    valid = []
    incomplete = missing = 0
    for reply in replies:
        if "transport_ms" not in reply:
            missing += 1
            continue
        spans = reply["transport_ms"]
        if (not isinstance(spans, dict) or spans.keys() != set(_WIRE_PHASES)
                or any(type(v) is not int or v < 0 for v in spans.values())
                or sum(spans.values()) != reply["exchange_ms"]):
            incomplete += 1
            continue
        valid.append(spans)
    return {
        "measured": len(valid), "unmeasured": missing, "invalid": incomplete,
        "phases_ms": {k: _read_costs([s[k] for s in valid]) for k in _WIRE_PHASES},
        "at_least_500_ms": {
            "exchanges": sum(sum(s.values()) >= 500 for s in valid),
            "phases_ms": {
                k: _read_costs([s[k] for s in valid if sum(s.values()) >= 500]) for k in _WIRE_PHASES
            },
        },
    }


def summarize(samples):
    """Measure one process clock. Never infer light output or execution from the ACK."""
    exchange, before, changed, last_old, reads, gap = [], [], [], [], [], []
    initial, recheck, verify = [], [], []
    paired_reads, replies = [], []
    readback_rows, missed_probes, completed_polls = [], [], []
    groups = {name: _poll_windows() for name in ("live_initial", "signed_baseline")}
    observed = {name: [] for name in groups}
    counts = dict.fromkeys(groups, 0)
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
            source = "signed_baseline"
        else:
            initial.append(rows[0]["read_ms"])
            paired_reads.append(rows[0]["read_ms"] + rows[1]["read_ms"])
            source = "live_initial"
        group = groups[source]
        counts[source] += 1
        recheck.append(rows[1]["read_ms"])
        # Per-read costs include every recorded poll. Do not charge the wait
        # between polls to the gateway or count it as part of a single read.
        completed_polls.extend(rows[3:])
        readback_rows.extend((row["read_ms"], row.get("readback_ms")) for row in rows[3:])
        exchange.append(ack["exchange_ms"])
        replies.append(ack)
        before.append(ack["elapsed_ms"] - ack["exchange_ms"])
        missed_probes.extend(ack.get("missed_probe_ms", []))
        # Misses occur in a gap between completed reads. Report these
        # separately, since a failed read establishes neither lamp state.
        stale = busy = end = 0
        last_old_start = None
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
                observed[source].append(_Change(
                    rows[1]["read_ms"], ack["exchange_ms"], row["elapsed_ms"], end, busy, last_old_start,
                ))
                changed.append(end)
                reads.append(n)
                gap.append(end - stale)
                break
            stale = end
            last_old_start = start
        last_old.append(stale)
        if len(rows) > 3:
            active.append(busy)
            waiting.append(max(0, end - busy))
    return {
        "excluded": skipped,
        "acknowledged": len(exchange),
        "no_power_change_observed": len(exchange) - len(changed),
        "first_change_costs_by_source": {
            source: _change_costs(turns, counts[source]) for source, turns in observed.items()
        },
        "field_start_to_send_ms": _timings(before),
        "initial_read_ms": _read_costs(initial),
        "pre_send_recheck_ms": _read_costs(recheck),
        # A signed initial sample was read earlier by the employee plugin.
        # Never count its verification as field I/O or pair two different turns.
        "baseline_verify_ms": _timings(verify),
        "both_pre_write_reads_ms": _read_costs(paired_reads),
        "post_ack_read_ms": _read_costs([ms for ms, _ in readback_rows]),
        "post_ack_by_path": _readback_costs(readback_rows),
        "post_ack_completed_queries": completed_queries(completed_polls),
        "missed_probe_ms": _read_costs(missed_probes),
        # Include unchanged trials up to their last poll. Exclude late
        # verification reads after a change and ACKs without any readback.
        "through_first_change_or_last_poll": {
            "read_ms_per_write": _timings(active),
            "other_ms_per_write": _timings(waiting),
            "by_poll_start_after_ack": windows,
            "by_initial_source": groups,
        },
        "gateway_exchange_ms": _timings(exchange),
        "gateway_transport": _transport_costs(replies),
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
