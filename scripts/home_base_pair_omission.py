"""Offline-only supplemental checks for unregistered targets in two-lamp requests.

The original omission check has already run. This pass cannot reopen a stop,
select a command or nominate the target of any physical action.
"""

from __future__ import annotations

from copy import deepcopy

from home_base_counted_pair import matched_extra
from home_base_lamp_bridge import _catalog_goals, _check_envelope
from home_base_pair_verdict import room_pair
from home_base_target_spans import Tagger as Tagger


def review_pair(room, text, proposal, first, second, *, registered_rooms=(), counted=False):
    """Keep every prior refusal. Only a common exact range can add a new veto.

    Load two separately pinned local checkpoints with home_base_span_replay.restore.
    Sharing a range is a diagnostic signal, not evidence of model independence.
    """
    proposal = deepcopy(proposal)
    _check_envelope(room, text, proposal, allow_status=True, counted=counted)
    if proposal["route"] != "write":
        return proposal
    names = room_pair(room, text)
    _catalog_goals(room, text, proposal, set(names), registered_rooms)
    if matched_extra(room, text, first, second):
        return dict(proposal, route="stop", steps=[], preserve=[], abstained="matched_extra_target")
    return proposal
