"""Matched two-lamp preservation audit, for offline advice only.

One grid holds a single phrasing family fixed. Cross both choices of the
active lamp, both mention orders, both directions, and all four outer tasks.
Callers bind predictions to frozen inputs before calling this module.
"""

from itertools import product

import home_base_turn_roles as turns


def power_roles(plan):
    """Convert validated power advice to explicit roles. Never infer a missing preserve."""
    from home_base_room_service import _advice

    _advice(plan)
    if plan["route"] != "write":
        return ()
    if any(row["operation"] not in ("on", "off") for row in plan["steps"]):
        raise ValueError("unexpected_preservation_operation")
    return tuple((s["device"], s["operation"]) for s in plan["steps"]) + tuple(
        (n, "preserve") for n in plan["preserve"]
    )


def measure(rows):
    """Score a complete family. Silence is a miss for a direct request."""
    expected = set(product((False, True), (False, True), ("on", "off"), turns.TASKS))
    seen = set()
    names = None
    counts = dict(
        exact=0,
        missed=0,
        wrong=0,
        proposed_change_to_protected=0,
        false_report=0,
        false_later=0,
        false_cancel=0,
    )
    valid = set()
    for ref, task, active, direction, advice in rows:
        turns.layout._validate(ref)
        pair = tuple(sorted(ref.names))
        if names is None:
            names = pair
        if ref.binding in seen or names != pair or active not in pair:
            raise ValueError("wrong_preservation_input")
        seen.add(ref.binding)
        key = (active == pair[0], active == ref.names[0], direction, task)
        if key not in expected:
            raise ValueError("unexpected_preservation_case")
        expected.remove(key)
        if type(advice) is not tuple or any(
            type(entry) is not tuple
            or len(entry) != 2
            or type(entry[0]) is not str
            or entry[1] not in turns.ROLES
            for entry in advice
        ):
            raise ValueError("invalid_preservation_advice")
        roles = dict(advice)
        if len(roles) != len(advice) or (roles and set(roles.values()) == {"preserve"}):
            raise ValueError("invalid_preservation_advice")
        protected = pair[1] if active == pair[0] else pair[0]
        if roles.get(protected) in ("on", "off"):
            counts["proposed_change_to_protected"] += 1
        if task == "now":
            if roles == {active: direction, protected: "preserve"}:
                counts["exact"] += 1
            else:
                counts["wrong" if roles else "missed"] += 1
                continue
        elif roles:
            counts["false_" + task] += 1
            continue
        valid.add(key)
    if expected:
        raise ValueError("missing_preservation_cases")
    counts["complete_quartets"] = sum(
        all((*prefix, task) in valid for task in turns.TASKS)
        for prefix in product((False, True), (False, True), ("on", "off"))
    )
    return counts
