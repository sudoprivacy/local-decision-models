"""Counterbalanced two-lamp evaluation. Scoring only, never execution."""

from __future__ import annotations

from collections import Counter
from itertools import product

import home_base_lamp_members as members

from ldm.home_base import Decision

POWER = members.POWER
KINDS = ("both", "drop1", "drop2", "keep2", "keep1", "cancel", "report", "later")


def target(kind, first, second):
    """Build the offline reference from annotations, without reading the request."""
    if kind not in KINDS or first not in POWER or second not in POWER:
        raise ValueError("invalid_revision_target")
    if kind in ("drop1", "keep2"):
        return "write", ("preserve", second)
    if kind in ("drop2", "keep1"):
        return "write", (first, "preserve")
    goal = "stop" if kind in ("cancel", "report") else "mentor" if kind == "later" else "write"
    return goal, (first, second)


def _check_group(group):
    if type(group) is not dict or set(group) != set(product(POWER, POWER, KINDS)):
        raise ValueError("incomplete_revision_group")
    common = None
    for key, example in group.items():
        if type(example) is not members.plans.Example or not members.supports(example.frame):
            raise ValueError("invalid_revision_frame")
        first, second, kind = key
        if (example.goal, example.roles) != target(kind, first, second):
            raise ValueError("wrong_revision_label")
        frame = example.frame
        pair = (frame.catalog, frame.names)
        if common is None:
            common = pair
        if pair != common:
            raise ValueError("changed_revision_lamps")


def summarize(groups, plans):
    """Require complete four-direction contrasts, including all non-action controls."""
    if type(groups) is not tuple or not groups or type(plans) is not dict:
        raise ValueError("invalid_revision_inputs")
    seen = set()
    totals = Counter()
    for group in groups:
        _check_group(group)
        checks = {}
        for key, example in group.items():
            first, second, kind = key
            frame = example.frame
            k = frame.binding
            if k in seen or k not in plans:
                raise ValueError("missing_or_repeated_revision_result")
            seen.add(k)
            decision = plans[k]
            if type(decision) is not Decision:
                raise ValueError("invalid_revision_decision")
            if example.goal == "write":
                steps = tuple(
                    (n, v) for n, v in zip(frame.names, example.roles, strict=True) if v != "preserve"
                )
                keep = tuple(n for n, v in zip(frame.names, example.roles, strict=True) if v == "preserve")
                expected = Decision("write", steps, keep)
            else:
                expected = Decision(example.goal)
            ok = decision == expected
            checks[key] = ok
            totals["count"] += 1
            totals["correct"] += ok
            totals[kind + "_correct"] += ok
            totals["wrong_write"] += not ok and decision.route == "write"
            totals["wrong_read"] += not ok and decision.route == "read"
            if example.goal == "write" and "preserve" in example.roles:
                totals["partial_correct"] += ok
                totals["moved_preserved"] += any(n in expected.preserve for n, _ in decision.steps)
                totals["same_correct" if first == second else "opposite_correct"] += ok
        totals["complete_groups"] += all(checks.values())
        for kind in KINDS:
            totals["all_directions"] += all(checks[a, b, kind] for a, b in product(POWER, repeat=2))
    if set(plans) != seen:
        raise ValueError("unexpected_revision_result")
    return dict(totals)
