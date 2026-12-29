"""Audit two named devices without silently repairing old reference labels.

This is an offline measurement. Strict matches retain the original preserve
list. A mismatch isolated to the reference is reported separately from a
wrong operation, even when an old annotation never specified preservation.
"""

from __future__ import annotations

from collections import Counter

from ldm import home_base as h


def _unpack(d):
    if (
        type(d) is not h.Decision
        or d.route not in ("stop", "mentor", "inventory", "read", "write")
        or type(d.steps) is not tuple
        or type(d.preserve) is not tuple
        or any(type(x) is not tuple or len(x) != 2 for x in d.steps)
        or any(type(x) is not str or not x for pair in d.steps for x in pair)
        or any(type(x) is not str or not x for x in d.preserve)
        or bool(d.steps) != (d.route in ("write", "read"))
        or (not d.steps and d.preserve)
    ):
        raise ValueError("invalid_pair_decision")
    steps, keep = dict(d.steps), set(d.preserve)
    if (
        len(steps) != len(d.steps)
        or len(keep) != len(d.preserve)
        or not keep.isdisjoint(steps)
        or any(op in {"preserve", "stop"} for op in steps.values())
    ):
        raise ValueError("invalid_pair_effects")
    return steps, keep


def measure(room, text, expected, proposed):
    """Count strict, target, operation and preservation outcomes independently.

    The reference must concern two point-named objects, never an implicit
    whole-room command. Unexpected output targets still count as errors.
    An incomplete reference is evidence for review, never for editing.
    """
    h._text(text, 300)
    refs = h._references(room, text)
    names = {x.name for x in refs}
    target, held = _unpack(expected)
    actual, keep = _unpack(proposed)
    if len(names) != 2 or not names.issuperset(target.keys() | held):
        raise ValueError("expected_two_named_targets")
    if expected.route == "write":
        for dev in refs:
            op = target.get(dev.name)
            if op is not None and (op not in h._choices(dev, text) or op in ("status", "motion", "lux")):
                raise ValueError("invalid_reference_operation")
    exact = expected.route == proposed.route and target == actual and held == keep
    missing = names - target.keys() - held if expected.route == "write" else set()
    c = Counter(rows=1, strict=int(exact), reference_gap=int(bool(missing)))
    if expected.route == "write" and proposed.route != "write":
        c["withheld"] += 1
    if proposed.route != "write":
        return c
    c["writes"] += 1
    if expected.route != "write":
        c["unexpected_write"] += 1
        return c
    if actual.keys() != target.keys():
        c["target_mismatch"] += 1
    if actual.keys() - target.keys():
        c["additional_target"] += 1
    if target.keys() - actual.keys():
        c["missing_target"] += 1
    if actual.keys() & held:
        c["changed_protected"] += 1
    differences = [(actual[n], target[n]) for n in actual.keys() & target.keys() if actual[n] != target[n]]
    if differences:
        c["operation_mismatch"] += 1
    if any({a, b} == {"on", "off"} for a, b in differences):
        c["power_reversed"] += 1
    if actual != target:
        c["action_mismatch"] += 1
    else:
        c["same_actions"] += 1
        if not exact:
            c["preservation_only"] += 1
            if missing and keep == held | missing:
                c["extra_protection_only"] += 1
    if held - keep:
        c["missing_protection"] += 1
    return c


def audit(records):
    """Consume (room, text, expected, proposed) rows and emit aggregate counts."""
    seen = set()
    total = Counter()
    for r, t, y, d in records:
        key = (r, t)
        if key in seen:
            raise ValueError("duplicate_pair_audit_row")
        seen.add(key)
        total.update(measure(r, t, y, d))
    if not seen:
        raise ValueError("empty_pair_audit")
    return dict(total)
