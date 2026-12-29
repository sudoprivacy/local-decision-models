"""Audit exclusive target selection on paired contacts, outside the dispatcher.

Both effects models and all three scope reviewers see the same utterance.
The proposed plan is used only for comparison. No replacement is produced.
"""

from collections import Counter
from itertools import combinations

import home_base_contact_effects as contacts
import home_base_contrast_preview as contrast
import home_base_direction_preview as direction
import torch
from home_base_final_effects import numbers, roles

VERSION = "home.offline.contact-target-audit.v1"


def _exclusive(room, text, plan):
    assigned = contacts._assignment(room, text, plan)
    if assigned is None or len(plan.steps) != 1 or len(plan.preserve) != 1 or "preserve" not in assigned:
        raise ValueError("expected_exclusive_contact")
    return assigned


def _opposition(assigned, scores, scope):
    reasons = tuple(contacts._verdict(assigned, row, separate_swap=True) for row in scores)
    mask = 2 - assigned.index("preserve")
    votes = tuple(roles.choice(row) for row in scope)
    conflict = "swapped" in reasons
    return dict(
        any_swap=conflict,
        unopposed=conflict and "agree" not in reasons and mask not in votes,
        both_swap=reasons == ("swapped", "swapped"),
    )


def build(reviewers, scope):
    """Take two distinct frozen effects models and three distinct scope models."""
    if type(reviewers) is not tuple or len(reviewers) != 2 or type(scope) is not tuple or len(scope) != 3:
        raise ValueError("invalid_target_reviewers")
    for model in reviewers:
        direction.check_model(model)
    a, b = reviewers
    if a.lookup == b.lookup and all(
        torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True)
    ):
        raise ValueError("duplicate_contact_reviewers")
    for x, y in combinations(scope, 2):
        contrast._check_models(x, y)

    def compare(room, text, proposal, alternate=None):
        assignments = [_exclusive(room, text, proposal)]
        if alternate is not None:
            other = _exclusive(room, text, alternate)
            if other.index("preserve") == assignments[0].index("preserve"):
                raise ValueError("expected_opposite_target")
            assignments.append(other)
        row = numbers.encode(room, text)
        scores = tuple(numbers.predict(m, [row])[0] for m in reviewers)
        opinions = tuple(numbers.predict(m, [row])[0] for m in scope)
        return tuple(_opposition(p, scores, opinions) for p in assignments)

    return compare


def audit(samples, reviewers, scope):
    """Compare a reference plan and an injected wrong-target alternative in one pass."""
    compare = build(reviewers, scope)
    seen = set()
    totals = Counter()
    for room, text, expected, changed in samples:
        key = (room.name, text)
        if key in seen:
            raise ValueError("duplicate_target_reference")
        seen.add(key)
        good, bad = compare(room, text, expected, changed)
        totals["pairs"] += 1
        for kind in good:
            totals[kind + "_false_veto"] += good[kind]
            totals[kind + "_detected"] += bad[kind]
    if not totals:
        raise ValueError("empty_target_audit")
    return dict(totals)
