"""Compare the unchanged reference proposal and two learned offline reviews."""

from __future__ import annotations

import home_base_cancel_reference as reference
from home_base_cancel import _check
from home_base_cancel_learn import Review
from home_base_prepare import encoded, sha


def compare(text, tasks, room, probabilities, review):
    """Permit the learned readout to narrow a missing direction, never change a named lamp.

    The original intent, timing, reference and order still have to pass. In
    particular a conflict does not fall back to the original proposal. The two
    candidate outputs are local ordinals, never journal keys or instructions.
    """
    _check(type(review) is Review and sha(encoded(reference.batch(text, tasks))) == review.binding)
    baseline = reference.compare(text, tasks, probabilities, room)
    outcomes = dict(original=baseline["proposal"], veto=0, learned=0)
    direction = review.direction
    if direction is None or baseline["power"] not in ("none", direction):
        return outcomes
    if baseline["reference"] != "name" and baseline["power"] != direction:
        return outcomes
    votes = [baseline["intent"], baseline["order"], baseline["reference"], direction, baseline["timing"]]
    selected = reference._resolve(text, tasks, votes, room)["proposal"]
    if selected and baseline["proposal"] in (0, selected):
        outcomes["learned"] = selected
        if selected == baseline["proposal"]:
            outcomes["veto"] = selected
    return outcomes
