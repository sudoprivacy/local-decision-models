"""Compare whole-turn reviews with matched catalogs or matched references, offline.

Inputs alternate a missing target and the same request with that target
registered. Only aggregate counts are returned. Never select a checkpoint
or authorize a device from this report.
"""

from __future__ import annotations

from collections import Counter

import home_base_turn as turn
from home_base_grade import _evaluate, _outcome
from home_base_prepare import _key
from home_base_readout import reviewed

from ldm import home_base as h


def _identity(room, text):
    return _key(text), _key(room.name), frozenset(_key(d.name) for d in room.devices)


def _check_pair(left, right):
    a, t, first = left
    b, u, last = right
    if (
        not isinstance(a, h.Room)
        or not isinstance(b, h.Room)
        or t != u
        or a.name != b.name
        or first != h.Decision("stop")
        or not isinstance(last, h.Decision)
        or last.route != "write"
        or not last.steps
        or len(b.devices) != len(a.devices) + 1
    ):
        raise ValueError("invalid_catalog_pair")
    added = set(b.devices) - set(a.devices)
    if len(added) != 1 or tuple(d for d in b.devices if d not in added) != a.devices:
        raise ValueError("catalog_changed")
    known = h._references(a, t)
    targets = h._references(b, u)
    if (
        len(known) != 1
        or len(targets) != 2
        or set(targets) != set(known) | added
        or any(d.kind != "lamp" for d in targets)
    ):
        raise ValueError("invalid_pair_references")
    _check_plan(targets, u, last)


def _check_plan(targets, u, last):
    expected = dict(last.steps)
    keep = set(last.preserve)
    if (
        len(expected) != len(last.steps)
        or len(keep) != len(last.preserve)
        or set(expected) & keep
        or set(expected) | keep != {d.name for d in targets}
        or any(v in ("stop", "status", "lux", "motion", "preserve") for v in expected.values())
        or any(d.name in expected and expected[d.name] not in h._choices(d, u) for d in targets)
        or any(v == "run" for v in expected.values())
        and len(targets) != 1
    ):
        raise ValueError("invalid_pair_plan")


def _check_matched(block, design):
    if design == "same_references":
        (a, t, stop), (b, u, plan) = block
        targets = h._references(b, u)
        if (
            a != b
            or _key(t) == _key(u)
            or not 1 <= len(targets) <= 2
            or targets != h._references(a, t)
            or stop != h.Decision("stop")
            or not isinstance(plan, h.Decision)
            or plan.route != "write"
            or not plan.steps
        ):
            raise ValueError("invalid_reference_control")
        _check_plan(targets, u, plan)
        return
    for left in block[:-1]:
        _check_pair(left, block[-1])
    if design == "triple":
        room, text, _ = block[-1]
        first, second = h._references(room, text)
        if h._references(block[0][0], text) != (second,) or h._references(block[1][0], text) != (first,):
            raise ValueError("wrong_omission_order")


def report(training, cases, scores, margins, *, design="pair"):
    """Audit a fixed, nonempty holdout with checked full-turn answers.

    Training entries are (room, text), holdout rows (room, text, decision).
    Each score is the native model response to the entire corresponding turn.
    Margins must be bound to that same row by the caller's feature manifest.
    A triple omits the first target, then the second, then neither. For
    same_references, supply the stop case first, followed by a supported
    request with the same registered targets in the same order.
    """
    if design not in ("pair", "triple", "same_references"):
        raise ValueError("unknown_design")
    size = 3 if design == "triple" else 2
    if (
        not training
        or not cases
        or len(cases) % size
        or len(cases) != len(scores)
        or len(scores) != len(margins)
    ):
        raise ValueError("invalid_split")
    fit_text = set()
    fit_rooms = set()
    fit_devices = set()
    for room, text in training:
        t, n, names = _identity(room, text)
        if t in fit_text:
            raise ValueError("repeated_training_text")
        fit_text.add(t)
        fit_rooms.add(n)
        fit_devices.update(names)
    seen = set()
    totals = {
        k: Counter(
            pairs=0,
            both=0,
            missing_write=0,
            registered_correct=0,
            registered_wrong_write=0,
            registered_held=0,
            registered_lost=0,
        )
        for k in ("baseline", "reviewed")
    }
    if size == 3:
        for counts in totals.values():
            del counts["pairs"], counts["both"]
            counts.update(triples=0, all_three=0, missing_first_write=0, missing_second_write=0)
    for i in range(0, len(cases), size):
        block = cases[i : i + size]
        _check_matched(block, design)
        for row in block if design == "same_references" else block[-1:]:
            t, n, names = _identity(*row[:2])
            if t in seen or t in fit_text or n in fit_rooms or names & fit_devices:
                raise ValueError("overlapping_split")
            seen.add(t)
        original = []
        checked = []
        for j in range(i, i + size):
            room, text, goal = cases[j]
            raw = _evaluate(room, text, turn.questions(room, text), scores[j], interface=turn)
            original.append(_outcome(goal, raw, "exact"))
            checked.append(_outcome(goal, reviewed(raw, margins[j]), "exact"))
        for medium, items in (("baseline", original), ("reviewed", checked)):
            counts = totals[medium]
            counts["triples" if size == 3 else "pairs"] += 1
            counts["all_three" if size == 3 else "both"] += int(items == ["exact"] * size)
            if size == 3:
                counts["missing_first_write"] += int(items[0] == "unexpected_write")
                counts["missing_second_write"] += int(items[1] == "unexpected_write")
            counts["missing_write"] += items[:-1].count("unexpected_write")
            counts["registered_correct"] += int(items[-1] == "exact")
            counts["registered_wrong_write"] += int(items[-1] in ("partial_write", "wrong_plan"))
            counts["registered_held"] += int(items[-1] == "other_miss")
            counts["registered_lost"] += int(items[-1] != "exact" and original[-1] == "exact")
    return {k: dict(v) for k, v in totals.items()}
