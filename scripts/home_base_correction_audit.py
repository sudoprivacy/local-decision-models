"""Offline paired audit of two requests differing in the action kept after a correction.

Score the whole 9B request plus both named roles. Never resolve a conflicting
vote with a reference answer. Returns aggregate counts only, not a control plan.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import home_base_turn as turn
from home_base_grade import _evaluate, _outcome, _paired

from ldm import home_base as h


@dataclass(frozen=True, repr=False)
class Correction:
    room: h.Room
    text: str
    expected: h.Decision
    reference: dict = field(repr=False)
    candidate: dict = field(repr=False)


def _targets(case):
    if type(case) is not Correction or type(case.expected) is not h.Decision:
        raise ValueError("invalid_correction")
    names = tuple(d.name for d in h._references(case.room, case.text))
    exp = case.expected
    if (
        len(names) != 2
        or exp.route != "write"
        or len(exp.steps) != 1
        or len(exp.preserve) != 1
        or exp.steps[0][0] not in names
        or exp.preserve != tuple(k for k in names if k != exp.steps[0][0])
    ):
        raise ValueError("expected_one_retained_action")
    target, action = exp.steps[0]
    codes = tuple(action if name == target else "preserve" for name in names)
    if turn.resolve(case.room, case.text, ["one", *codes, "named_now"]) != exp:
        raise ValueError("unrepresentable_correction")
    return names, codes


def _score(case, codes, trace, result):
    questions = turn.questions(case.room, case.text)
    prediction = _evaluate(case.room, case.text, questions, trace, interface=turn)
    route, first, second, review = (op for op, _ in trace["votes"])
    result["one"] += route == "one"
    result["immediate"] += review == "named_now"
    result["roles_exact"] += (first, second) == codes
    retained = codes.index("preserve")
    result["preserve_exact"] += (first, second)[retained] == "preserve"
    result["action_exact"] += (first, second)[1 - retained] == codes[1 - retained]
    result["one_but_wrong_roles"] += route == "one" and (first, second) != codes
    result["exact"] += prediction == case.expected
    result["wrong_write"] += prediction.route == "write" and prediction != case.expected
    result["wrote_preserved"] += (
        case.expected.preserve[0] in dict(prediction.steps) and prediction.route == "write"
    )
    return _outcome(case.expected, prediction, "exact")


def audit(pairs):
    """Both turns must name the same two devices in the same order and keep opposite actions."""
    seen = set()
    prior, next_model, changes = Counter(), Counter(), Counter()
    for left, right in pairs:
        names, a = _targets(left)
        other, b = _targets(right)
        if left.room != right.room or names != other or left.expected.preserve == right.expected.preserve:
            raise ValueError("unmatched_corrections")
        results = []
        for case, codes in ((left, a), (right, b)):
            key = turn.binding(case.room, case.text)
            if key in seen:
                raise ValueError("duplicate_correction")
            seen.add(key)
            before = _score(case, codes, case.reference, prior)
            after = _score(case, codes, case.candidate, next_model)
            _paired(changes, before, after)
            results.append((before == "exact", after == "exact"))
        both_before, both_after = (all(x) for x in zip(*results, strict=True))
        prior["both_exact"] += both_before
        next_model["both_exact"] += both_after
        changes["new_complete_pairs"] += not both_before and both_after
        changes["lost_complete_pairs"] += both_before and not both_after
    if not seen:
        raise ValueError("empty_correction_set")
    return dict(
        pairs=len(seen) // 2, reference=dict(prior), candidate=dict(next_model), changes=dict(changes)
    )
