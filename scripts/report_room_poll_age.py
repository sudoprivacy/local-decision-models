"""Measure readiness of a hypothetical periodic room cache, without using it for control.

Input records are [slot, request_start_us, result_ready_us], measured with
one monotonic clock relative to a fixed observation window. Only include
completed authorized reads of the same stable room. Missing slots are gaps.
The age of our local request starts at dispatch, not at reply. The gateway
may itself have cached a prior device report, so even a timely read here
cannot attest to when a device changed or replace a live check.
"""

import argparse
import json
from pathlib import Path
from statistics import median


def _positive(n):
    if type(n) is not int or n <= 0:
        raise ValueError("positive integer required")
    return n


def summarize(capture, budgets_ms=(100, 250, 500, 1000)):
    """Integrate each completed sample's availability until replaced or too old.

    Coverage includes cold start and missed polls. New polls in flight cannot
    supply a result. This is a fraction of elapsed time, not an observed rate
    of cache hits on employee messages.
    """
    if (not isinstance(capture, dict) or capture.get("stable") is not True
            or type(capture.get("hardware_writes")) is not int or capture["hardware_writes"] != 0):
        raise ValueError("expected a stable, read-only run")
    interval = _positive(capture.get("interval_ms")) * 1000
    window = _positive(capture.get("window_ms")) * 1000
    devices = _positive(capture.get("devices"))
    records = capture.get("records")
    if not isinstance(records, list) or not records or window % interval:
        raise ValueError("missing reads or incomplete window")
    covered = {_positive(limit): 0 for limit in budgets_ms}
    if not covered:
        raise ValueError("missing age budget")
    previous_slot, previous_ready = -1, 0
    durations, usable = [], []
    for row in records:
        if (not isinstance(row, list) or len(row) != 3 or any(type(n) is not int for n in row)):
            raise ValueError("invalid poll")
        slot, start, ready = row
        if (slot <= previous_slot or not slot * interval <= start < min(window, (slot + 1) * interval)
                or start < previous_ready or ready < start):
            raise ValueError("invalid polling order")
        durations.append(ready - start)
        if ready < window:
            usable.append((start, ready))
        previous_slot, previous_ready = slot, ready

    until = window
    for start, ready in reversed(usable):
        for limit in covered:
            covered[limit] += max(0, min(until, start + limit * 1000) - ready)
        until = ready
    return {
        "devices": devices, "interval_ms": interval // 1000, "window_ms": window // 1000,
        "reads": len(records), "missed_slots": window // interval - len(records),
        "completed_inside": len(usable), "no_sample_ms": until / 1000,
        "request_to_ready_ms": {"median": median(durations) / 1000, "max": max(durations) / 1000},
        "time_covered_pct_by_request_age_ms": {
            str(limit): round(duration * 100 / window, 3) for limit, duration in covered.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    try:
        result = summarize(json.loads(args.export.read_bytes()))
    except (OSError, ValueError, TypeError, OverflowError):
        parser.error("invalid or unavailable read-only polling export")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
