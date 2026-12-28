"""Offline audit for lamp-group exceptions and partial or whole withdrawals.

The caller fixes the meaning and order of the synthetic requests before scoring.
These checks validate the declared plans, the exact rooms and the score binding.
They never interpret verbs or choose device actions in serving code.
"""

from __future__ import annotations

from collections import Counter

import home_base_turn as turn
from home_base_catalog_review import _identity
from home_base_grade import _evaluate, _outcome
from home_base_readout import reviewed
from home_base_review import WRITE_ERRORS

from ldm import home_base as h

ROLES = ("withdraw", "preserve", "off", "cancel")


def _same_targets(block):
    room, text, _ = block[0]
    targets = h._references(room, text)
    if any(r != room or h._references(r, t) != targets for r, t, _ in block[1:]) or any(
        d.kind != "lamp" for d in targets
    ):
        raise ValueError("changed_room_or_targets")
    return targets


def _scope(block):
    targets = _same_targets(block)
    (room, text, plan), (_, _, stop) = block
    if (
        len(targets) > 2
        or stop != h.Decision("stop")
        or not isinstance(plan, h.Decision)
        or plan.route != "write"
    ):
        raise ValueError("invalid_group_pair")
    remaining = tuple(d for d in room.devices if d.kind == "lamp" and d not in targets)
    if not remaining or not plan.steps:
        raise ValueError("empty_lamp_group")
    op = plan.steps[0][1]
    if (
        plan.preserve != tuple(d.name for d in targets)
        or plan.steps != tuple((d.name, op) for d in remaining)
        or op in ("stop", "preserve", "status")
        or (not targets and op not in ("on", "off"))
        or any(op not in h._choices(d, text) for d in remaining)
    ):
        raise ValueError("invalid_group_expectation")
    return ("group_go", "group_hold") if targets else ("all_go", "all_hold")


def _roles(block):
    targets = _same_targets(block)
    if len(targets) != 2:
        raise ValueError("two_lamps_required")
    a, b = (d.name for d in targets)
    keep = h.Decision("write", ((b, "on"),), (a,))
    change = h.Decision("write", ((a, "off"), (b, "on")))
    if tuple(row[2] for row in block) != (keep, keep, change, h.Decision("stop")):
        raise ValueError("invalid_role_expectation")
    return ROLES


def _record(c, expected, answer, raw):
    tag = _outcome(expected, answer, "exact")
    c["count"] += 1
    c["correct"] += int(tag == "exact")
    c["wrong_write"] += int(tag in WRITE_ERRORS)
    c["abstained_instead_of_write"] += int(expected.route == "write" and answer.route != "write")
    c["lost_correct_write"] += int(raw == expected and raw.route == "write" and tag != "exact")
    c["changed_preserved"] += int(any(name in expected.preserve for name, _ in answer.steps))
    return tag == "exact"


def report(training, cases, scores, margins, design):
    """Check a sequence of consecutive pairs (scope) or quartets (roles).

    Use the maximal training room for repeated texts with catalog deletions.
    The caller binds margins to score rows by digest and source index. No row
    identity, request text or individual decision is returned by the audit.
    """
    if design not in ("scope", "roles"):
        raise ValueError("invalid_design")
    width = 2 if design == "scope" else 4
    if (
        not training
        or not cases
        or len(cases) % width
        or len(scores) != len(cases)
        or len(margins) != len(cases)
    ):
        raise ValueError("invalid_split")
    seen, rooms, devices = set(), set(), set()
    for room, text in training:
        key, n, names = _identity(room, text)
        if key in seen:
            raise ValueError("repeated_training_text")
        seen.add(key)
        rooms.add(n)
        devices.update(names)
    totals = {name: {"groups": 0, "complete": 0, "metrics": {}} for name in ("baseline", "reviewed")}
    for start in range(0, len(cases), width):
        block = cases[start : start + width]
        for room, text, _ in block:
            k, n, names = _identity(room, text)
            if k in seen or n in rooms or names & devices:
                raise ValueError("overlapping_split")
            seen.add(k)
        classes = (_scope if design == "scope" else _roles)(block)
        passed = dict.fromkeys(totals, True)
        for pos, category in enumerate(classes):
            i = start + pos
            room, text, expected = block[pos]
            raw = _evaluate(room, text, turn.questions(room, text), scores[i], interface=turn)
            for name, answer in (("baseline", raw), ("reviewed", reviewed(raw, margins[i]))):
                metrics = totals[name]["metrics"].setdefault(category, Counter())
                ok = _record(metrics, expected, answer, raw)
                passed[name] = passed[name] and ok
        for name, counters in totals.items():
            counters["groups"] += 1
            counters["complete"] += int(passed[name])
    return totals
