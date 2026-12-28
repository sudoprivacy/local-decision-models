"""Compare hypothetical role assignments against archived 9B decisions only.

This diagnostic deliberately measures the risks of filling an abstention.
Do not use it as recovery or authorization for a device action.
"""

from __future__ import annotations

import home_base_active_roles as roles
import home_base_lamp_groups as group
import home_base_turn as turn
from home_base_grade import _evaluate

from ldm import home_base as h


def compare(room, text, response, model):
    """Return (native, counterfactual, role) with the same registered targets.

    A proposed retained operation must already be the corresponding 9B choice.
    This comparison applies *before* any site, catalog or authority checks.
    """
    batch = turn.questions(room, text)
    original = _evaluate(room, text, batch, response, interface=turn)
    if (
        original.route != "stop"
        or len(h._references(room, text)) != 2
        or response["votes"][-1][0] != "named_now"
    ):
        return original, original, None
    (scores,) = model.predict([roles.encode(room, text)])
    role = roles.choice(scores)
    if role not in (roles.FIRST_ONLY, roles.SECOND_ONLY):
        return original, original, role
    selected = 0 if role == roles.FIRST_ONLY else 1
    op = response["votes"][1 + selected][0]
    if op in (None, "stop", "preserve", "motion", "lux", "status", "run"):
        return original, original, role
    votes = ["preserve", "preserve"]
    votes[selected] = op
    candidate = group.resolve(room, text, ["one", *votes])
    if candidate.route != "write" or len(candidate.steps) != 1 or len(candidate.preserve) != 1:
        return original, original, role
    return original, candidate, role


def compare_single_intent(room, text, response, model):
    """Explore only a contradiction between one named operation and two power votes.

    A deferral, explicit stop, group request or uncertain device vote cannot
    be rescued here. This does not check the transcript for a third target.
    """
    original, candidate, role = compare(room, text, response, model)
    if original == candidate:
        return original, original, role
    intent, left, right, _ = [v[0] for v in response["votes"]]
    if intent != "one" or left not in ("on", "off") or right not in ("on", "off"):
        return original, original, role
    return original, candidate, role
