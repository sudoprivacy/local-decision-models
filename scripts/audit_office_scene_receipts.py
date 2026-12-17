"""Read a bound user's scene ledger without opening a gateway or emitting private records.

Delays start at entry to the scene executor. They do not measure keypress,
planning, browser rendering, or the physical time until a light emits light.
"""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median
from time import time

_FIELDS = {
    "power_observed": ("requested_power", "power_after", bool),
    "contact_observed": ("requested_closed", "contact_after", bool),
    "position_observed": ("requested_position", "position_after", int),
}


def confirmed(code, seq, receipt):
    key = "group-" + hashlib.sha256(f"{code}/{seq}".encode()).hexdigest()
    if (receipt.get("message") != key or receipt.get("executed") is not True
            or receipt.get("gateway_ack") is not True or receipt.get("status") not in _FIELDS):
        return False
    intent, result, kind = _FIELDS[receipt["status"]]
    goal = receipt.get(intent)
    if type(goal) is not kind or type(receipt.get(result)) is not kind or goal != receipt[result]:
        return False
    if kind is int:
        return 0 <= goal <= 100 and type(receipt.get("target_after")) is int and receipt["target_after"] == goal
    if receipt["status"] == "contact_observed":
        return receipt.get("other_contacts_unchanged") is True
    return True


def classify(state, record, code, items):
    report = record.get("report") or {}
    steps = (record.get("initial") or {}).get("changes")
    total = report.get("targets")
    count = len(items)
    if (state != "verified" or report.get("status") != "verified" or report.get("complete") is not True
            or report.get("other_properties_unchanged") is not True
            or type(total) is not int or total <= 0 or type(report.get("at_goal")) is not int
            or report["at_goal"] != total or type(report.get("verified_writes")) is not int
            or report["verified_writes"] != count or type(report.get("initially_at_goal")) is not int
            or not isinstance(steps, list) or len(steps) != count or count > total
            or report["initially_at_goal"] != total - count):
        return "unresolved"
    if any(not 0 <= seq < total or not confirmed(code, seq, data) for seq, data in items):
        return "unresolved"
    return "changed" if items else "already_at_goal"


def timing(report, changed):
    keys = ["to_final_result"]
    if changed:
        keys[:0] = ["to_first_field_call", "to_first_verified_receipt"]
    values = [(report.get("timings_ms") or {}).get(key) for key in keys]
    if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values):
        return {}
    if values != sorted(values):
        return {}
    result = dict(zip(keys, values, strict=True))
    # Phase timers can overlap. Do not add them up or impute missing measurements.
    for phase in ("field_calls", "member_scoring", "initial_room_read",
                  "between_writes_room_reads", "final_room_read"):
        ms = report["timings_ms"].get(phase)
        if type(ms) in (float, int) and math.isfinite(ms) and 0 <= ms <= result["to_final_result"]:
            result[phase] = ms
    return result


def phase_summary(runs):
    """Per-phase coverage can vary even for successful runs from the same version."""
    phases = defaultdict(list)
    fractions = []
    for row in runs:
        for key, ms in row.items():
            if not key.startswith("to_"):
                phases[key].append(ms)
        if "field_calls" in row and row["to_final_result"] > 0:
            fractions.append(100 * row["field_calls"] / row["to_final_result"])
    return {
        "phases": {key: dict(runs=len(samples), median_ms=round(median(samples), 1))
                   for key, samples in sorted(phases.items())},
        "field_calls_share": dict(runs=len(fractions), median_percent=round(median(fractions), 1)
                                  if fractions else None),
    }


def summarize(database, binding, name, since):
    """Require exact actor/thread and scene. Read headers and children in one transaction."""
    if any(not isinstance(x, str) or not x.strip() for x in (binding["actor"], binding["thread"], name)):
        raise ValueError("Missing employee, thread or scene")
    groups = defaultdict(list)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        batches = db.execute("SELECT code,source,state,plan FROM batches WHERE actor=? AND thread=? "
                             "AND created>=?", (binding["actor"], binding["thread"], since))
        for code, source, state, plan in batches:
            record = json.loads(plan)
            if (record.get("scene") or {}).get("name") != name:
                continue
            items = [(seq, json.loads(data)) for seq, data in db.execute(
                "SELECT seq,data FROM batch_items WHERE code=?", (code,))]
            outcome = classify(state, record, code, items)
            mode = "scheduled" if source.startswith("cron:") else "message"
            size = len(items) if outcome != "unresolved" else None
            measures = timing(record["report"], bool(size)) if size is not None else {}
            groups[mode, outcome, size].append(measures)
    results = []
    for (mode, outcome, size), runs in sorted(groups.items()):
        valid = [run for run in runs if run]
        times = {key: round(median(v[key] for v in valid), 1)
                 for key in valid[0] if key.startswith("to_")} if valid else {}
        results.append(dict(source=mode, result=outcome, verified_per_run=size, runs=len(runs),
                            timed_runs=len(valid), executor_median_ms=times, **phase_summary(valid)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--days", type=int, default=5, choices=range(1, 32))
    args = parser.parse_args()
    summary = summarize(args.ledger, json.loads(args.binding.read_bytes()), args.scene, time() - 86400 * args.days)
    print(json.dumps(summary, allow_nan=False))
