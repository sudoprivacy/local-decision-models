"""Compare complete local home plans across blinded, pinned JSONL exports.

This is an offline audit. There is no model, network, delivery or approval
endpoint. Only aggregate counts are returned, including for repeated exports.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import home_base_plan_coverage as coverage
import home_base_quantity_audit as quantities
from home_base_grade import _outcome, _paired
from home_base_prepare import private_path, sha

from ldm import home_base as home


class Comparison(NamedTuple):
    goal: home.Decision | None
    before: home.Decision
    after: home.Decision
    metric: str


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate_field")
    return data


def _read(path, digest):
    private_path(path)
    limit = 16 * 1024 * 1024
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("invalid_export")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or sha(raw) != digest:
        raise ValueError("unverified_export")
    lines = raw.splitlines()
    if not 1 <= len(lines) <= 4096 or any(not line or len(line) > 262144 for line in lines):
        raise ValueError("invalid_export_size")
    return [json.loads(line, object_pairs_hook=_unique, parse_constant=_reject) for line in lines]


def _reject(_):
    raise ValueError("invalid_number")


def _label(data, first, second):
    if type(data) is not dict or set(data) != {"record", "metric", "expected", "split", "contrast"}:
        raise ValueError("invalid_input")
    goal = data["expected"]
    if goal is not None:
        if (
            type(goal) is not dict
            or set(goal) != {"route", "steps", "preserve"}
            or type(goal["steps"]) is not list
            or type(goal["preserve"]) is not list
            or any(
                type(pair) is not list or len(pair) != 2 or any(type(x) is not str for x in pair)
                for pair in goal["steps"]
            )
            or any(type(n) is not str for n in goal["preserve"])
        ):
            raise ValueError("invalid_expected_plan")
        goal = home.Decision(goal["route"], tuple(map(tuple, goal["steps"])), tuple(goal["preserve"]))
    return coverage.Sample(data["record"], goal, first, second, data["metric"])


def _validate_shape(receipt):
    plan = receipt["plan"]
    required = {"schema", "mode", "executed", "request_binding", "route", "steps", "preserve", "inference_ms"}
    if type(plan) is not dict or set(plan) - {"abstained"} != required:
        raise ValueError("invalid_plan_shape")
    duration = plan["inference_ms"]
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration < 0
        or ("abstained" in plan and (type(plan["abstained"]) is not str or not plan["abstained"]))
        or type(plan["preserve"]) is not list
        or type(plan["steps"]) is not list
        or any(type(n) is not str for n in plan["preserve"])
        or any(
            type(step) is not dict
            or type(step.get("device")) is not str
            or type(step.get("operation")) is not str
            or any(type(step[k]) is not int for k in ("value", "channel") if k in step)
            for step in plan["steps"]
        )
    ):
        raise ValueError("invalid_plan_value")


def _check(sample):
    for receipt in (sample.reference, sample.candidate):
        _validate_shape(receipt)
    record = sample.record
    room = coverage._input(record)
    devices = {d.name: d for d in room.devices}
    text = record["text"]
    args = quantities.preview.amounts(room, text)
    if args is None:
        key, (metric, goal, first, second), _ = coverage._check(sample)
    else:
        metric, goal = sample.metric, sample.expected
        if metric not in ("no_write", "no_power", "plan", "intent") or (goal is None) != (
            metric in ("no_write", "no_power")
        ):
            raise ValueError("invalid_metric")
        if goal is not None:
            goal = coverage._checked(goal, devices, args.text)
        first, second = (quantities.checked(record, r) for r in (sample.reference, sample.candidate))
        key = coverage.turn.binding(room, text), tuple(sorted(record["registered_rooms"]))
    return key, Comparison(goal, first, second, metric), room


def _contrast(room, text, comparison):
    goal = comparison.goal
    refs = home._references(room, text)
    if (
        goal is None
        or len(refs) != 2
        or any(d.kind != "lamp" for d in refs)
        or goal.route != "write"
        or any(op not in ("on", "off") for _, op in goal.steps)
        or {d.name for d in refs} != set(dict(goal.steps)) | set(goal.preserve)
    ):
        raise ValueError("invalid_power_contrast")
    return room, tuple(d.name for d in refs), comparison


def _triples(groups):
    stats = Counter()
    for rows in groups.values():
        if (
            len(rows) != 3
            or len({(room, names, registry, c.metric) for room, names, c, registry in rows}) != 1
        ):
            raise ValueError("incomplete_contrast")
        keeps = [c.goal for _, _, c, _ in rows if len(c.goal.preserve) == 1]
        if len(keeps) != 1:
            raise ValueError("expected_one_preserve")
        keep = keeps[0]
        (target,) = keep.preserve
        variants = {tuple(sorted((*keep.steps, (target, op)))) for op in ("on", "off")}
        if {c.goal.steps for _, _, c, _ in rows if not c.goal.preserve} != variants:
            raise ValueError("wrong_fixed_states")
        stats["groups"] += 1
        for side in ("before", "after"):
            stats[side + "_complete"] += all(getattr(c, side) == c.goal for _, _, c, _ in rows)
            for _, _, c, _ in rows:
                plan = getattr(c, side)
                if plan.route == "write":
                    if c.goal.preserve:
                        stats[side + "_changed_protected"] += target in dict(plan.steps)
                    else:
                        stats[side + "_mistook_fixed_for_keep"] += target in plan.preserve
    return dict(stats)


def _count(total, item):
    g, a, b, metric = item
    if g is None:
        first, second = (_outcome(None, arm, metric) for arm in (a, b))
        _paired(total[metric], first, second)
        total[metric]["before_violations"] += first == "violation"
        total[metric]["after_violations"] += second == "violation"
        return
    for key, plan in (("before", a), ("after", b)):
        coverage._classify(total[key], g, plan)
        if g.route in ("read", "inventory", "write"):
            coverage._classify(total["local_" + key], g, plan)
    _paired(total["paired"], _outcome(g, a, "exact"), _outcome(g, b, "exact"))
    total["paired"]["new_or_changed_wrong_action"] += b.route == "write" and b.steps not in (a.steps, g.steps)


def audit(labels, reference, candidate):
    """Report all seen requests once and count matched changes by operation family."""
    splits = defaultdict(lambda: defaultdict(Counter))
    operations = defaultdict(lambda: defaultdict(Counter))
    groups = defaultdict(list)
    seen = {}
    repeated = 0
    for data, first, second in zip(labels, reference, candidate, strict=True):
        sample = _label(data, first, second)
        split, group = data["split"], data["contrast"]
        if split not in ("new_rooms", "history", "development", "protocol") or (
            group is not None and (type(group) is not int or group < 0)
        ):
            raise ValueError("invalid_partition")
        key, item, room = _check(sample)
        if key in seen:
            if seen[key] != (item, split, group):
                raise ValueError("conflicting_repeat")
            repeated += 1
            continue
        seen[key] = item, split, group
        if group is not None:
            groups[split, group].append((*_contrast(room, sample.record["text"], item), key[1]))
        _count(splits[split], item)
        _count(splits["all"], item)
        if item.goal:
            devices = {d.name: d.kind for d in room.devices}
            families = {devices[name] + "/" + op.split(":")[0] for name, op in item.goal.steps}
            if item.goal.route == "inventory":
                families.add("room/inventory")
            for family in families:
                _count(operations[family], item)
    if not seen or not operations:
        raise ValueError("missing_local_goals")
    catalog = coverage.capabilities()
    return dict(
        version="home.offline.plan-comparison.v1",
        unique=len(seen),
        repeated=repeated,
        missing=[family for family in catalog if family not in operations],
        splits=dict(splits),
        operations=dict(operations),
        contrasts=_triples(groups),
    )


def compare(labels, reference, candidate, labels_sha256, reference_sha256, candidate_sha256):
    return audit(
        _read(labels, labels_sha256), _read(reference, reference_sha256), _read(candidate, candidate_sha256)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("labels", "reference", "candidate"):
        parser.add_argument("--" + item, required=True, type=Path)
        parser.add_argument("--" + item + "-sha256", required=True)
    args = vars(parser.parse_args())
    try:
        result = compare(**args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError):
        parser.error("Invalid private comparison. Check digests, partitions, goals and bound receipts.")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
