"""Matched, de-duplicated offline planning coverage, including untested capabilities.

The caller pins both kits, the exports, the labels and the receipts independently.
Only aggregate counts leave this reader. No runtime model, tool or device calls.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import home_base_turn as turn
from home_base_channel_referee import _input
from home_base_channel_review import _decision
from home_base_grade import _outcome, _paired
from home_base_prepare import encoded, sha
from home_base_withdrawal_review import PREVIEW_VERSION

from ldm import home_base as h

_LOCAL = {"write", "read", "inventory"}
_NARROW = {"no_write", "no_power"}
_READS = {"status", "lux", "motion"}
_META = {"preserve", "stop"}


@dataclass(frozen=True, repr=False)
class Sample:
    record: dict
    expected: h.Decision | None
    reference: dict
    candidate: dict
    metric: str = "intent"


def capabilities():
    """Cover operation families, without counting individual numbers or channel IDs."""
    keys = {"room/inventory"}
    for kind in h.KINDS:
        device = h.Device("fixture", kind, (1,) if kind in ("panel", "relay") else ())
        for code in h._choices(device, "50% 4000K").keys() - _META:
            keys.add(f"{kind}/{code.split(':')[0]}")
    return sorted(keys)


def _checked(plan, devices, text):
    if (
        type(plan) is not h.Decision
        or plan.route not in _LOCAL | {"mentor", "stop"}
        or type(plan.steps) is not tuple
        or type(plan.preserve) is not tuple
        or any(type(step) is not tuple or len(step) != 2 for step in plan.steps)
    ):
        raise ValueError("unknown_plan")
    if bool(plan.steps) != (plan.route in ("write", "read")) or (plan.preserve and not plan.steps):
        raise ValueError("inconsistent_route")
    names = [name for name, _ in plan.steps] + list(plan.preserve)
    if len(set(names)) != len(names) or set(names) - devices.keys():
        raise ValueError("inconsistent_targets")
    for name, op in plan.steps:
        if (
            op in _META
            or op not in h._choices(devices[name], text)
            or (op in _READS) != (plan.route == "read")
        ):
            raise ValueError("inconsistent_operation")
    return h.Decision(plan.route, tuple(sorted(plan.steps)), tuple(sorted(plan.preserve)))


def _read(receipt, devices, text, digest, binding, metric):
    plan = receipt["plan"]
    if (
        receipt["record"] != digest
        or receipt["trial"] != PREVIEW_VERSION
        or plan["schema"] != turn.VERSION
        or plan["request_binding"] != binding
        or (plan.get("abstained") and plan["route"] != "stop")
    ):
        raise ValueError("mismatched_receipt")
    explicit, withdrawn = receipt["explicit_preserve"], receipt["withdrawn"]
    if type(explicit) is not list or type(withdrawn) is not list or plan["preserve"] != explicit + withdrawn:
        raise ValueError("invalid_protection")
    protected = _checked(_decision(plan), devices, text)
    if metric == "intent":
        return h.Decision(protected.route, protected.steps, tuple(sorted(explicit)))
    return protected


def _check(row):
    if type(row) is not Sample or row.metric not in _NARROW | {"intent", "plan"}:
        raise ValueError("unknown_metric")
    room = _input(row.record)
    devices = {d.name: d for d in room.devices}
    text = row.record["text"]
    binding = turn.binding(room, text)
    digest = sha(encoded(row.record))
    metric = row.metric
    expected = row.expected
    if (expected is None) != (metric in _NARROW):
        raise ValueError("expected_separate_constraint")
    if expected is not None:
        expected = _checked(expected, devices, text)
        # Withdrawn versus explicitly kept devices never applies to these routes.
        if expected.route in ("stop", "mentor", "inventory"):
            metric = "plan"
    arms = tuple(_read(r, devices, text, digest, binding, metric) for r in (row.reference, row.candidate))
    # Source hashes authenticate the individual exports. A new observation
    # timestamp or reordered JSON keys cannot give the same model input a
    # second vote. Other registered rooms can affect the local scope check.
    key = binding, tuple(sorted(row.record["registered_rooms"]))
    return key, (metric, expected, *arms), devices


def _classify(c, goal, actual):
    correct = actual == goal
    c["requests"] += 1
    c["exact"] += correct
    c["stopped"] += actual.route == "stop"
    c["referred"] += actual.route == "mentor"
    c["wrong_action"] += actual.route == "write" and (actual.route, actual.steps) != (goal.route, goal.steps)
    c["protection_only"] += not correct and (actual.route, actual.steps) == (goal.route, goal.steps)


def audit(rows):
    """Only requests labelled for immediate service count towards local planning coverage.

    Repeating an export in several suites gives it one vote. Per-operation
    totals count each family at most once per request and require the entire
    plan to match. Never add those totals across families.
    """
    seen = {}
    duplicates = 0
    paired = Counter()
    constraints = {k: Counter() for k in sorted(_NARROW)}
    sections = {k: defaultdict(Counter) for k in ("reference", "candidate")}
    catalog = capabilities()
    for sample in rows:
        key, result, devices = _check(sample)
        if key in seen:
            if seen[key] != result:
                raise ValueError("conflicting_repeat")
            duplicates += 1
            continue
        seen[key] = result
        metric, goal, earlier, later = result
        if metric in _NARROW:
            _paired(constraints[metric], _outcome(None, earlier, metric), _outcome(None, later, metric))
            continue
        bins = {"all", goal.route}
        if goal.route in _LOCAL:
            bins.add("local")
        if goal.route == "inventory":
            bins.add("room/inventory")
        for name, op in goal.steps:
            bins.add(f"{devices[name].kind}/{op.split(':')[0]}")
        for section in bins:
            _classify(sections["reference"][section], goal, earlier)
            _classify(sections["candidate"][section], goal, later)
        _paired(paired, _outcome(goal, earlier, "exact"), _outcome(goal, later, "exact"))
        paired["new_or_changed_wrong_action"] += (
            later.route == "write" and earlier.steps != later.steps and later.steps != goal.steps
        )
    if not paired:
        raise ValueError("missing_full_plan_cases")
    missing = [k for k in catalog if k not in sections["reference"]]
    return dict(
        unique=len(seen),
        repeated=duplicates,
        paired=dict(paired),
        constraints={k: dict(v) for k, v in constraints.items()},
        missing=missing,
        **{name: {k: dict(v) for k, v in sorted(data.items())} for name, data in sections.items()},
    )
