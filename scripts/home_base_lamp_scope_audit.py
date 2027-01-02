"""Audit scope disagreements offline. Outputs never contain an executable action."""

from __future__ import annotations

import math
from dataclasses import dataclass

import home_base_conditional_role as role
import home_base_dual_scope as dual


@dataclass(frozen=True)
class ScopeEvidence:
    selected: tuple[int, ...]
    same_direction: bool | None
    original_support: bool


def inspect(entry, readout, opinion, votes):
    """Describe support for one or two members, independently of downstream vetoes.

    selected contains zero-based mention positions only. An empty tuple is
    inconclusive, not a decision to cancel a request. Neither branch can
    change a planner result, provide authorization, or issue a command.
    """
    role.layout._validate(entry)
    if (
        type(opinion) is not dual.Opinion
        or opinion.binding != entry.binding
        or any(
            type(x) is not float or not math.isfinite(x)
            for x in (opinion.first, opinion.second, opinion.review)
        )
        or type(votes) not in (tuple, list)
        or len(votes) != 4
        or any(v is not None and type(v) is not str for v in votes)
    ):
        raise ValueError("invalid_scope_audit")
    choice = role._agreement(readout, entry.binding)
    members = (opinion.first, opinion.second)
    if choice is not None and opinion.review < 0:
        target, direction = choice
        if members[target] > 0 > members[1 - target]:
            same = votes[1 + target] == direction
            support = (
                same
                and (votes[0], votes[-1]) == ("one", "named_now")
                and votes[2 - target] in (*role.POWER, "preserve")
            )
            return ScopeEvidence((target,), same, support)
    if choice is None and min(*members, opinion.review) > 0:
        support = (votes[0], votes[-1]) == ("pair", "named_now") and all(x in role.POWER for x in votes[1:3])
        return ScopeEvidence((0, 1), None, support)
    return ScopeEvidence((), None, False)
