"""Paired offline audit of whole-home routes. Never authorizes execution."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import home_base_matched_routes as routes

plans = routes.plans


@dataclass(frozen=True, repr=False)
class Trial:
    room: plans.home.Room
    text: str
    target: plans.Example
    prior: plans.Prediction
    proposal: plans.Prediction
    review: plans.Purpose


def _score(row, source, contract, review_key):
    example = row.target
    if (
        type(example) is not plans.Example
        or type(row.prior) is not plans.Prediction
        or type(row.proposal) is not plans.Prediction
        or row.prior.roles != row.proposal.roles
        or example.frame != plans.frames.identify(row.room, row.text)
    ):
        raise ValueError("changed_route_comparison")
    route, _ = plans._labels(example, "described")
    goal = plans.home.resolve(row.room, row.text, (route, *example.roles))
    if goal.route != example.goal:
        raise ValueError("inconsistent_route_goal")
    before = plans.reviewed(
        row.room, row.text, row.prior, row.review, contract=source, review_contract=review_key
    )
    raw = plans.resolve(row.room, row.text, row.proposal, contract=contract)
    after = plans.reviewed(
        row.room, row.text, row.proposal, row.review, contract=contract, review_contract=review_key
    )
    # Reconstruct the expected route with the original per-device predictions.
    # This is solely a diagnostic upper bound. Never return a repaired plan.
    attainable = plans.home.resolve(row.room, row.text, (route, *row.prior.roles)) == goal
    return goal, before, raw, after, attainable


def compare(rows, *, source, contract, review_key):
    """Return aggregate evidence only. Count new wrong actions even if totals fall."""
    if (
        type(rows) is not tuple
        or not 1 <= len(rows) <= routes.ridge.MAX_ROWS
        or any(type(row) is not Trial for row in rows)
        or not all(plans._pin(k) for k in (source, contract, review_key))
        or len({source, contract, review_key}) != 3
    ):
        raise ValueError("invalid_route_comparison")
    seen = set()
    totals = Counter()
    for row in rows:
        goal, before, raw, after, attainable = _score(row, source, contract, review_key)
        key = row.target.frame.binding
        if key in seen:
            raise ValueError("duplicate_route_comparison")
        seen.add(key)
        totals["count"] += 1
        totals["previous_exact"] += before == goal
        totals["exact"] += after == goal
        totals["gains"] += before != goal and after == goal
        totals["losses"] += before == goal and after != goal
        for kind in ("write", "read"):
            error = after.route == kind and after != goal
            prior_error = before.route == kind and before != goal
            totals[f"wrong_{kind}"] += error
            totals[f"new_wrong_{kind}"] += error and before != after
            totals[f"removed_wrong_{kind}"] += prior_error and before != after
        if goal.route in ("read", "write") and after != goal:
            # Attribute at the earliest demonstrable bottleneck. A later
            # check may also have objected to the same incomplete request.
            if not attainable:
                totals["device_error"] += 1
            elif raw != goal:
                totals["route_error"] += 1
            else:
                totals["review_error"] += 1
    return dict(totals)
