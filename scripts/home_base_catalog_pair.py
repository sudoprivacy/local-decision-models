"""Audit paired lamp requests in an arbitrary offline catalog, with no field projection.

Only synthetic or approved local inputs belong here. The caller pins the catalog,
proposals and answers separately. A digest correlates an answer, never grants authority.
"""

from __future__ import annotations

from dataclasses import dataclass

import home_base_pair_protection as protection
import home_base_turn as turn
from home_base_lamp_bridge import _catalog_goals, _check_envelope
from home_base_pair_verdict import digest, parse, question, room_pair

from ldm.mentor.pair_evaluation import _validate_goals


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
    room, text, proposal, review, expected, *, registered_rooms=(), revision=False, protect_first=False
):
    """A null expectation tests only that no immediate write was proposed.

    The review is a locally archived, independently collected raw answer.
    A missing answer or unscorable pair must not earn credit as a correct refusal.
    """
    names = room_pair(room, text)
    if type(revision) is not bool or type(protect_first) is not bool or (revision and protect_first):
        raise ValueError("invalid_review_variant")
    q = protection.question(text, names) if protect_first else question(text, names, revision=revision)
    targets = set(names)
    if expected is not None:
        _validate_goals(text, expected)
        if set(expected) != targets:
            raise ValueError("wrong_reference_targets")
    _check_envelope(room, text, proposal, allow_status=True)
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
    before = _classify(student, expected)
    if review["raw"] is None:
        return Outcome(before, "missing", "missing", before == "correct", False)
    decode = protection.parse if protect_first else parse
    teacher = decode(text, names, review["raw"])
    after = _classify(student if student == teacher else None, expected)
    return Outcome(
        before,
        _classify(teacher, expected),
        after,
        before == "correct" and after != "correct",
        before == "incorrect_write" and after != "incorrect_write",
    )
