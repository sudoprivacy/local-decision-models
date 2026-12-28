"""Counterfactual evaluation of a frozen two-lamp readout, never dispatch."""

from __future__ import annotations

import home_base_power_head as head
import home_base_turn as turn
from home_base_grade import _evaluate

from ldm import home_base as h


def compare(room, text, response, scores):
    """Return (native, diagnostic) for the very same input and bound score rows.

    The caller verifies the version and order of the frozen feature and head
    artifacts before providing scores. A high score is not an approval.
    """
    batch = turn.questions(room, text)
    before = _evaluate(room, text, batch, response, interface=turn)
    choice = head.choose(scores, require_majority=True)
    alternative = head.proposal(room, text, choice)
    route, first, second, review = [v[0] for v in response["votes"]]
    if (
        before != h.Decision("stop")
        or review != "named_now"
        or route != "one"
        or len(alternative.steps) != 1
        or len(alternative.preserve) != 1
    ):
        return before, before
    for vote, assignment in zip((first, second), head.PAIRS[choice], strict=True):
        if assignment != "preserve" and vote != assignment:
            return before, before
    return before, alternative


def compare_power_conflict(room, text, response, scores):
    """Narrow the counterfactual to a conflict of one versus two power votes.

    A target-level stop, tie or non-power vote is never permission to infer
    preservation. Keeping the broad comparison separate makes its regressions
    reproducible. Neither diagnostic can establish catalog completeness.
    """
    before, candidate = compare(room, text, response, scores)
    if any(vote not in ("on", "off") for vote, _ in response["votes"][1:-1]):
        return before, before
    return before, candidate
