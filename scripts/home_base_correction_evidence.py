"""Cross-check a correction on a scored synthetic room turn. No dispatch or plan rewriting."""

from copy import deepcopy

import home_base_goal_replay as replay
import home_base_values as values

from ldm import home_base
from ldm.mentor import pair_correction


def audit(record, trace, *, complete):
    """Use the complete original vote vectors, never a replacement sentence.

    None means outside this study. A matching comparison is evidence about
    interpretation only. The original planner and execution checks are unchanged.
    """
    source = deepcopy(record)
    room = replay.preview._input(source)
    text = source["text"]
    named = home_base._references(room, text)
    if len(named) != 2 or any(d.kind != "lamp" for d in named):
        return None
    lamps = tuple(d.name for d in room.devices if d.kind == "lamp")
    if (
        not 2 <= len(lamps) <= 8
        or values._sources(room, text) != []
        or replay.preview.amounts(room, text) is not None
    ):
        return None
    batch = replay.questions(source, final_state=True)
    scored = replay._verified(batch, deepcopy(trace))
    votes = tuple(label for label, _ in scored["votes"])
    return pair_correction.audit(text, lamps, votes, complete=complete)
