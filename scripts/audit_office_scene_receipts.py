"""Read a bound user's scene ledger without opening a gateway or emitting private records.

Delays start at entry to the scene executor. They do not measure keypress,
planning, browser rendering, or the physical time until a light emits light.
"""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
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
    if (type(seq) is not int or seq < 0 or not isinstance(receipt, dict)
            or not isinstance(receipt.get("status"), str)):
        return False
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
    if (any(not confirmed(code, seq, data) or seq >= total for seq, data in items)
            or len({seq for seq, _ in items}) != count or not matched_goals(steps, items)):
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


_UNIT_PROPERTIES = {
    "contact_observed": "channel_power",
    "power_observed": "power",
    "position_observed": "position_percent",
}


def matched_goals(steps, items):
    """Check the multiset of property/goal pairs, even when dispatch order changed."""
    types = {_UNIT_PROPERTIES[k]: kind for k, (_, _, kind) in _FIELDS.items()}
    expected = Counter()
    for step in steps:
        if not isinstance(step, dict):
            return False
        prop, goal = step.get("property"), step.get("goal")
        if not isinstance(prop, str) or type(goal) is not types.get(prop):
            return False
        expected[prop, goal] += 1
    actual = Counter((_UNIT_PROPERTIES[data["status"]], data[_FIELDS[data["status"]][0]])
                     for _, data in items)
    return expected == actual


def partial_evidence(record, code, items):
    """Summarize child evidence on incomplete runs without assuming an unsent command."""
    total = (record.get("report") or {}).get("targets")
    multiplicity = Counter(seq for seq, _ in items)
    valid = Counter()
    started = 0
    for seq, data in items:
        if type(total) is not int or type(seq) is not int or not 0 <= seq < total or multiplicity[seq] != 1:
            continue
        if confirmed(code, seq, data):
            valid[_UNIT_PROPERTIES[data["status"]]] += 1
        elif (isinstance(data, dict) and data.get("status") == "started"
              and data.get("message") == "group-" + hashlib.sha256(f"{code}/{seq}".encode()).hexdigest()):
            started += 1
    return (valid["power"], valid["position_percent"], valid["channel_power"],
            started, len(items) - sum(valid.values()) - started)


def unit_sample(report, items, measures):
    """Count only timed waves whose per-property totals match the confirmed receipts."""
    units = report.get("field_units")
    if not items or not measures or not isinstance(units, list) or not units:
        return None
    expected = Counter(_UNIT_PROPERTIES[receipt["status"]] for _, receipt in items)
    observed = Counter()
    durations = []
    layout = []
    for unit in units:
        if not isinstance(unit, dict):
            return None
        prop, size, verified, ms = (unit.get(k) for k in ("property", "members", "verified", "elapsed_ms"))
        if (not isinstance(prop, str) or prop not in expected or type(size) is not int or size <= 0
                or type(verified) is not int or verified != size
                or type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0):
            return None
        observed[prop] += size
        layout.append((prop, size))
        durations.append(ms)
    # Elapsed time here includes receipt handling. These windows are disjoint.
    # Rounding each nanosecond timer to 0.001 ms can add a small rounding error.
    if observed != expected or sum(durations) > measures["to_final_result"] + (len(units) + 1) * 0.0005:
        return None
    return tuple(layout), durations


def unit_summary(samples):
    layouts = defaultdict(list)
    for layout, durations in samples:
        layouts[layout].append(durations)
    return {
        "covered_runs": len(samples),
        "layouts": [
            dict(runs=len(rows), units=[
                dict(property=prop, members=size, median_ms=round(median(row[i] for row in rows), 1))
                for i, (prop, size) in enumerate(layout)],
                median_total_ms=round(median(sum(row) for row in rows), 1))
            for layout, rows in sorted(layouts.items())
        ],
    }


def summarize(database, binding, name, since):
    """Require exact actor/thread and scene. Read headers and children in one transaction."""
    if any(not isinstance(x, str) or not x.strip() for x in (binding["actor"], binding["thread"], name)):
        raise ValueError("Missing employee, thread or scene")
    samples = defaultdict(list)
    groups = defaultdict(list)
    partial = defaultdict(Counter)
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
            if outcome == "unresolved":
                partial[mode][partial_evidence(record, code, items)] += 1
            size = len(items) if outcome != "unresolved" else None
            measures = timing(record["report"], bool(size)) if size is not None else {}
            groups[mode, outcome, size].append(measures)
            if size and (sample := unit_sample(record["report"], items, measures)):
                samples[mode, outcome, size].append(sample)
    results = []
    for (mode, outcome, size), runs in sorted(groups.items()):
        valid = [run for run in runs if run]
        times = {key: round(median(v[key] for v in valid), 1)
                 for key in valid[0] if key.startswith("to_")} if valid else {}
        results.append(dict(source=mode, result=outcome, verified_per_run=size, runs=len(runs),
                            timed_runs=len(valid), executor_median_ms=times, **phase_summary(valid),
                            field_units=unit_summary(samples[mode, outcome, size])))
        if outcome == "unresolved":
            results[-1]["partial_evidence"] = [
                dict(runs=n, confirmed_power=power, confirmed_position=position, confirmed_contact=contact,
                     started_only=started, other_unverified=missing)
                for (power, position, contact, started, missing), n in sorted(partial[mode].items())
            ]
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
