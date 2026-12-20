"""Compare isolated office history restores with the same read and two real model calls.

The probe checks the complete restored history, observation (excluding changing
sensors), target and action before saving a pair. No raw history or device IDs
belong in this aggregate. Do not combine these times with browser measurements.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

_ORDER = ((0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2))
_ACTIONS = (("turn_on", "keep"), ("turn_on", "keep"), ("read",), ("list_devices",))


def _times(values, size):
    if not isinstance(values, list) or len(values) != size or not all(
        type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values
    ):
        raise ValueError("expected finite nonnegative durations")
    return values


def _measure(row, mode, width):
    if type(row["mode"]) is not int or row["mode"] != mode or row["match"] is not True:
        raise ValueError("unmatched action or order")
    hist, start, observed, prepared, scoring, end = _times(row["ms"], 6)
    if not (start <= observed <= prepared <= end and hist <= prepared
            and abs(end - prepared - scoring) < 0.02 and (mode or hist <= start)):
        raise ValueError("inconsistent restore or observation timing")
    catalog, room = row["calls"]
    for call, span in ((catalog, prepared - start), (room, scoring)):
        _, wall = _times(call, 2)
        if wall > span + 1:
            raise ValueError("model call exceeds containing span")
    record = dict(observation=observed, preparation=prepared, scoring=scoring, decision=end)
    if width == 3:
        began, device, model = _times(row["ready"], 3)
        if not (began <= hist and start <= device <= observed and start <= model <= prepared):
            raise ValueError("inconsistent request submission")
        record.update(restore_begin=began, restore_work=hist - began, last_submission=max(device, model))
    elif "ready" in row:
        raise ValueError("unexpected request timing")
    return record


def summarize(capture):
    rows = capture["records"]
    if (capture["complete"] is not True or capture["unchanged"] is not True
            or type(capture["hardware_writes"]) is not int or capture["hardware_writes"] != 0
            or capture.get("error") or not isinstance(rows, list) or not rows):
        raise ValueError("expected a complete, read-only and unchanged run")
    width = len(rows[0])
    repeats = {2: 3, 3: 6}.get(width)
    if not repeats or len(rows) != 4 * repeats:
        raise ValueError("expected the complete paired or three-way study")
    data = [[] for _ in range(width)]
    for index, case in enumerate(rows):
        if not isinstance(case, list) or len(case) != width:
            raise ValueError("incomplete comparison")
        item = case[0]["item"]
        action = case[0]["action"]
        expected = _ORDER[(index // 4) % len(_ORDER)][index % 4]
        if type(item) is not int or item != expected or action not in _ACTIONS[expected]:
            raise ValueError("unknown scenario or unexpected replay order")
        for mode, row in enumerate(case):
            if type(row["item"]) is not int or row["item"] != item or row["action"] != action:
                raise ValueError("different cases or decisions")
            data[mode].append(_measure(row, mode, width))
    results = {}
    for mode, series in enumerate(data):
        comparisons = {}
        for prior in range(mode):
            diff = [before["decision"] - after["decision"]
                    for before, after in zip(data[prior], series, strict=True)]
            comparisons[prior] = dict(faster=sum(v > 0 for v in diff), median_saved_ms=round(median(diff), 3),
                                      worst_saved_ms=round(min(diff), 3))
        results[mode] = dict(
            median_ms={key: round(median(r[key] for r in series), 3) for key in series[0]},
            slowest_decision_ms=max(r["decision"] for r in series),
            versus=comparisons,
        )
    return dict(scope="history_to_advice", cases=len(rows), modes=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    opts = cli.parse_args()
    try:
        print(json.dumps(summarize(json.loads(opts.capture.read_bytes())), indent=2))
    except (OSError, TypeError, KeyError, ValueError, IndexError, OverflowError):
        cli.error("expected a complete office history/observation replay")
