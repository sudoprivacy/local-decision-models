"""Read-only verification of offline quantity receipts. No weights or model calls."""

from __future__ import annotations

import json
from collections import Counter

import home_base_plan_coverage as coverage
import home_base_quantity_preview as preview
from home_base_prepare import encoded, sha

from ldm import home_base as h


def _view(room, text, digest, result, *, original=False):
    devices = {d.name: d for d in room.devices}
    args = None if original else preview.amounts(room, text)
    if args is None:
        return coverage._read(result, devices, text, digest, preview.turn.binding(room, text), "plan")
    batch, _ = preview._questions(room, text, args)
    score = sha(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode())
    inner = preview.turn.binding(room, args.text)
    binding = sha(encoded([preview.VERSION, digest, score, inner, args.bindings]))
    plan = result["plan"]
    if (
        result["record"] != digest
        or result["trial"] != preview.VERSION
        or result["score_binding"] != score
        or result["review_binding"] != inner
        or plan["schema"] != preview.turn.VERSION
        or plan["request_binding"] != binding
        or (plan.get("abstained") and plan["route"] != "stop")
    ):
        raise ValueError("wrong_amount_receipt")
    # A quantity request never qualifies for the power-only withdrawal branch.
    if result["withdrawn"] != [] or result["explicit_preserve"] != plan["preserve"]:
        raise ValueError("invalid_amount_protection")
    draft = preview._decision(plan)
    if not preview._allowed(room, args, draft, plan):
        raise ValueError("invalid_amount_binding")
    return coverage._checked(draft, devices, args.text)


def checked(record, result):
    """Verify identities and value coverage, not score provenance or device authority."""
    room = preview._input(record)
    return _view(room, record["text"], sha(encoded(record)), result)


def audit(samples):
    """Compare original-kit and extended-kit full plans, counting repeated inputs once."""
    seen = {}
    reference, candidate, paired = Counter(), Counter(), Counter()
    duplicates = 0
    for sample in samples:
        if (
            type(sample) is not coverage.Sample
            or sample.metric != "plan"
            or type(sample.expected) is not h.Decision
        ):
            raise ValueError("full_plan_required")
        record = sample.record
        room = preview._input(record)
        text = record["text"]
        digest = sha(encoded(record))
        args = preview.amounts(room, text)
        goal = coverage._checked(
            sample.expected, {d.name: d for d in room.devices}, args.text if args else text
        )
        old = _view(room, text, digest, sample.reference, original=True)
        new = _view(room, text, digest, sample.candidate)
        key = (preview.turn.binding(room, text), tuple(sorted(record["registered_rooms"])))
        if key in seen:
            if seen[key] != (goal, old, new):
                raise ValueError("conflicting_repeat")
            duplicates += 1
            continue
        seen[key] = goal, old, new
        coverage._classify(reference, goal, old)
        coverage._classify(candidate, goal, new)
        paired["improved"] += new == goal and old != goal
        paired["regressed"] += new != goal and old == goal
        paired["new_wrong_action"] += (
            new.route == "write"
            and (new.route, new.steps) != (goal.route, goal.steps)
            and (new.route, new.steps) != (old.route, old.steps)
        )
    if not seen:
        raise ValueError("missing_full_plan_cases")
    return dict(
        unique=len(seen),
        repeated=duplicates,
        reference=dict(reference),
        candidate=dict(candidate),
        paired=dict(paired),
    )
