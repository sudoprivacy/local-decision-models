"""Compare receipt and observed-state latency from completed local office lamp pairs.

Pass explicit private Edge measurement files. No hardware or network access.
The saved-read calculation holds all other durations fixed. It neither models
network contention nor treats an acknowledgement as the time a lamp changed.
"""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median


def _millis(value):
    if type(value) is not int or value < 0:
        raise ValueError("invalid duration")
    return value


def _one(row):
    if not all(row[k] is True for k in (
        "submitted", "state_verified", "signed_baseline", "ordered_stream", "correlated_id", "confirmed_saved",
    )):
        raise ValueError("unverified turn")
    trace = row["trace"]
    if not isinstance(trace, list) or len(trace) < 4:
        raise ValueError("missing field trace")
    previous = -1
    for timestamp, duration in trace:
        if _millis(timestamp) < previous or _millis(duration) > timestamp:
            raise ValueError("inconsistent field trace")
        previous = timestamp
    read = _millis(row["fresh_ms"])
    ack = _millis(row["ack"])
    send = _millis(row["send"])
    observed = _millis(row["observed"])
    final = _millis(row["dom"]["finalPaint"])
    if (read != trace[1][1] or trace[2][0] != ack or trace[-1][0] != observed
            or not trace[0][0] <= trace[1][0] - read <= trace[1][0] <= send <= ack <= observed <= final):
        raise ValueError("unmatched field timestamps")
    metrics = row["metrics"]
    control = _millis(metrics["control_to_ack"])
    if not read <= control <= ack:
        raise ValueError("inconsistent control timing")
    return {
        "ack": ack,
        "model_calls": _millis(metrics["scene_catalog"]) + _millis(metrics["room_model"]),
        "control_to_ack": control,
        "last_read": read,
        "command_exchange": ack - send,
        "ack_to_observation": observed - ack,
        "observation_to_display": final - observed,
        "final_display": final,
    }


def summarize(reports, threshold=800):
    """Accept whole on/off pairs only. Quantiles use the nearest rank."""
    if not _millis(threshold):
        raise ValueError("empty threshold")
    seen, durations = set(), []
    for data in reports:
        records = data["records"]
        if (_millis(data["hardware_writes"]) != 2 or data["restored"] is not True
                or _millis(data["traffic"]["off_host"]) or len(records) != 2
                or records[0]["open"] is not True or records[1]["open"] is not False):
            raise ValueError("expected a restored pair on the local browser")
        for record in records:
            clock = _millis(record["clock"])
            if clock in seen:
                raise ValueError("duplicate measurement")
            seen.add(clock)
            durations.append(_one(record))
    if not durations:
        raise ValueError("no complete pairs")
    stats = {}
    for key in durations[0]:
        values = sorted(d[key] for d in durations)
        stats[key] = {"median_ms": median(values), "p90_ms": values[ceil(0.9 * len(values)) - 1]}
    late = [d for d in durations if d["ack"] >= threshold]
    adjusted = [d["ack"] - d["last_read"] for d in late]
    return {
        "count": len(durations), "under_ms": threshold, "timings": stats,
        "ack_under": len(durations) - len(late),
        "extra_under_if_last_read_free": sum(t < threshold for t in adjusted),
        "fastest_adjusted_miss_ms": min((t for t in adjusted if t >= threshold), default=None),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    parser.add_argument("--under-ms", type=int, default=800)
    args = parser.parse_args()
    try:
        report = summarize((json.loads(p.read_bytes()) for p in args.receipts), args.under_ms)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        parser.error("expected distinct, complete, verified local lamp timing pairs")
    print(json.dumps(report, sort_keys=True))
