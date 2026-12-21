"""Estimate single-lamp query costs from local Edge traces, without issuing commands.

Times share the browser's submit origin. Never combine separate attempts or
treat a gateway receipt as the time the lamp physically changed.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def _ms(value):
    return type(value) is int and value >= 0


def _stats(values):
    if not values:
        return None
    return {"n": len(values), "median": median(values), "p90": sorted(values)[math.ceil(0.9 * len(values)) - 1]}


def _verified(row):
    """Require one signed initial reading and exactly one fresh field check."""
    if not isinstance(row, dict) or not all(row.get(k) is True for k in (
        "submitted", "correlated_id", "signed_baseline", "state_verified"
    )):
        return False
    trace = row.get("trace")
    if not isinstance(trace, list) or not 4 <= len(trace) <= 25:
        return False
    prev = 0
    for pair in trace:
        if not isinstance(pair, list) or len(pair) != 2 or not all(map(_ms, pair)):
            return False
        end, duration = pair
        if end < prev or end - duration < prev - 1:  # individually rounded to milliseconds
            return False
        prev = end
    if not all(_ms(row.get(k)) for k in ("fresh_ms", "send", "ack", "observed")):
        return False
    return (trace[0][1] == 0 and trace[1][1] == row["fresh_ms"]
            and trace[1][0] <= row["send"] <= row["ack"]
            and trace[2] == [row["ack"], 0] and trace[-1][0] == row["observed"])


def summarize(rows, *, target_ms=800):
    """Hold all other timings fixed. This is a sensitivity check, not a measured speedup."""
    if not _ms(target_ms) or not target_ms:
        raise ValueError("Expected a positive integer ACK target in milliseconds")
    acks, free, rechecks, other, changed, busy, ages, final = [], [], [], [], [], [], [], []
    check_starts, late_starts, receipts = [], [], []
    excluded = 0
    for row in rows:
        if not _verified(row):
            excluded += 1
            continue
        ack, fresh = row["ack"], row["fresh_ms"]
        acks.append(ack)
        rechecks.append(fresh)
        free.append(ack - fresh)
        check_start = max(0, row["trace"][1][0] - fresh)
        check_starts.append(check_start)
        if check_start >= target_ms:
            late_starts.append(check_start - target_ms)
        polls = row["trace"][3:]
        elapsed = row["observed"] - ack
        changed.append(elapsed)
        cost = sum(ms for _, ms in polls)
        busy.append(cost)
        other.append(max(0, elapsed - cost))
        # Only a read STARTING at this offset establishes that we asked this late.
        # A slow old reply alone does not establish when the gateway sampled it.
        if len(polls) > 1:
            end, duration = polls[-2]
            ages.append(max(0, end - duration - ack))
        dom = row.get("dom")
        receipt = dom.get("receiptPaint") if isinstance(dom, dict) else None
        if _ms(receipt):
            receipts.append(receipt)
        paint = dom.get("finalPaint") if isinstance(dom, dict) else None
        if _ms(paint) and paint >= row["observed"]:
            final.append(paint)
    return {
        "target_ms": target_ms, "included": len(acks), "excluded": excluded,
        "enter_to_ack_ms": _stats(acks), "fresh_check_ms": _stats(rechecks),
        "enter_to_receipt_paint_ms": _stats(receipts),
        "missing_receipt_paint": len(acks) - len(receipts),
        "enter_to_fresh_check_start_ms": _stats(check_starts),
        "already_at_or_over_target_before_check": len(late_starts),
        "overrun_at_check_start_ms": _stats(late_starts),
        "observed_under_target": sum(t < target_ms for t in acks),
        "if_fresh_check_free": {
            "enter_to_ack_ms": _stats(free),
            "under_target": sum(t < target_ms for t in free),
            "still_missing_ms": _stats([t - target_ms for t in free if t >= target_ms]),
        },
        "ack_to_first_new_read_ms": _stats(changed),
        "post_ack_query_ms_per_turn": _stats(busy),
        "post_ack_other_ms_per_turn": _stats(other),
        "last_old_query_start_after_ack_ms": _stats(ages),
        "old_query_started_at_least_1s_after_ack": sum(t >= 1000 for t in ages),
        "enter_to_final_paint_ms": _stats(final),
        "missing_final_paint": len(acks) - len(final),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--target-ms", type=int, default=800)
    args = parser.parse_args()
    files = [path.resolve(strict=True) for path in args.paths]
    if len(files) != len(set(files)):
        parser.error("Each capture must be specified once")
    stream = (r for path in files for r in json.loads(path.read_bytes())["records"])
    print(json.dumps(summarize(stream, target_ms=args.target_ms), indent=2))
