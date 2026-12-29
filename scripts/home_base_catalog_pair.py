"""Audit paired lamp requests in an arbitrary offline catalog, with no field projection.

Only synthetic or approved local inputs belong here. The caller pins the catalog,
proposals and answers separately. A digest correlates an answer, never grants authority.
"""

from __future__ import annotations

from dataclasses import dataclass

import home_base_pair_protection as protection
import home_base_turn as turn
from home_base_lamp_bridge import _catalog_goals, _check_envelope
from home_base_pair_methods import reviewer
from home_base_pair_verdict import digest, question, room_pair

from ldm.mentor.pair_evaluation import _validate_goals

__all__ = ["Outcome", "compare_versions", "evaluate", "protection", "question"]


@dataclass(frozen=True)
class Outcome:
    """Score operation agreement only. No plan or device identity leaves the audit."""

    student: str
    reviewer: str
    joint: str
    lost_correct: bool
    intercepted_error: bool


def _classify(goals, expected):
    if goals is None:
        return "missed" if expected else "withheld"
    return "correct" if goals == expected else "incorrect_write"


def evaluate(
    room,
    text,
    proposal,
    review,
    expected,
    *,
    registered_rooms=(),
    version=None,
    revision=False,
    protect_first=False,
    counted=False,
):
    """A null expectation tests only that no immediate write was proposed.

    The review is a locally archived, independently collected raw answer.
    A missing answer or unscorable pair must not earn credit as a correct refusal.
    """
    method = reviewer(version, revision=revision, protect_first=protect_first)
    if expected is not None:
        _validate_goals(text, expected)
        if set(expected) != set(room_pair(room, text)):
            raise ValueError("wrong_reference_targets")
    student, teacher = _opinions(room, text, proposal, review, method, registered_rooms, counted=counted)
    before = _classify(student, expected)
    if review["raw"] is None:
        return Outcome(before, "missing", "missing", before == "correct", False)
    after = _classify(student if student == teacher else None, expected)
    return Outcome(
        before,
        _classify(teacher, expected),
        after,
        before == "correct" and after != "correct",
        before == "incorrect_write" and after != "incorrect_write",
    )


def _opinions(room, text, proposal, review, method, registered_rooms, *, counted=False):
    """Validate both records without consulting a reference label."""
    names = room_pair(room, text)
    q = method.question(text, names)
    targets = set(names)
    _check_envelope(room, text, proposal, allow_status=True, counted=counted)
    student = (
        _catalog_goals(room, text, proposal, targets, registered_rooms)
        if proposal["route"] == "write"
        else None
    )
    if (
        type(review) is not dict
        or set(review) != {"request_binding", "question_sha256", "raw", "elapsed_ms"}
        or review["request_binding"] != turn.binding(room, text)
        or review["question_sha256"] != digest(q)
        or type(review["elapsed_ms"]) is not int
        or not 0 <= review["elapsed_ms"] <= 15000
    ):
        raise ValueError("wrong_catalog_review")
    teacher = None if review["raw"] is None else method.parse(text, names, review["raw"])
    return student, teacher


def compare_versions(rows, *, baseline, candidate, count, registered_rooms=(), counted=False):
    """Paired offline audit on a single pinned proposal and reference per turn.

    Rows carry (room, text, proposal, reference, baseline receipt, candidate receipt).
    Fail on incomplete pairs instead of treating coverage differences as gains.
    The caller pins the source manifest. Only aggregate counts leave this function.
    """
    if (
        baseline is None
        or candidate is None
        or reviewer(baseline) == reviewer(candidate)
        or type(count) is not int
        or count <= 0
    ):
        raise ValueError("invalid_comparison_spec")
    groups = ("preserve_one", "change_both", "no_immediate_write")
    fields = (
        "baseline_correct",
        "candidate_correct",
        "gained",
        "lost",
        "baseline_wrong_write",
        "candidate_wrong_write",
    )
    result = {
        group: dict(count=0, reviewer=dict.fromkeys(fields, 0), joint=dict.fromkeys(fields, 0))
        for group in groups
    }
    seen = set()
    rooms = tuple(registered_rooms)
    for room, text, proposal, expected, old, new in rows:
        left, right = (
            evaluate(
                room,
                text,
                proposal,
                record,
                expected,
                registered_rooms=rooms,
                version=version,
                counted=counted,
            )
            for record, version in ((old, baseline), (new, candidate))
        )
        key = old["request_binding"]
        if key in seen or len(seen) >= count or "missing" in (left.joint, right.joint):
            raise ValueError("incomplete_or_repeated_review")
        seen.add(key)
        if expected is None:
            group = "no_immediate_write"
        else:
            group = "preserve_one" if any(g["op"] == "preserve" for g in expected.values()) else "change_both"
        bucket = result[group]
        bucket["count"] += 1
        for column in ("reviewer", "joint"):
            a, b = getattr(left, column), getattr(right, column)
            totals = bucket[column]
            totals["baseline_correct"] += a == "correct"
            totals["candidate_correct"] += b == "correct"
            totals["gained"] += a != "correct" and b == "correct"
            totals["lost"] += a == "correct" and b != "correct"
            totals["baseline_wrong_write"] += a == "incorrect_write"
            totals["candidate_wrong_write"] += b == "incorrect_write"
    if len(seen) != count:
        raise ValueError("incomplete_or_repeated_review")
    return result
