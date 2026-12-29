"""Offline-only supplemental checks for unregistered targets in two-lamp requests.

The original omission check has already run. This pass cannot reopen a stop,
select a command or nominate the target of any physical action.
"""

from __future__ import annotations

from copy import deepcopy

from home_base_lamp_bridge import _catalog_goals, _check_envelope
from home_base_pair_verdict import room_pair
from home_base_target_spans import EXTRA, Tagger, encode, labels


def _spans(model, row):
    if type(model) is not Tagger or model.training:
        raise ValueError("expected_frozen_detector")
    (spans,) = model.predict([row])
    if type(spans) is not tuple:
        raise ValueError("invalid_detected_ranges")
    labels(row, [(start, end, EXTRA) for start, end in spans])
    return frozenset(spans)


def review_pair(room, text, proposal, first, second, *, registered_rooms=()):
    """Keep every prior refusal. Only a common exact range can add a new veto.

    Load two separately pinned local checkpoints with home_base_span_replay.restore.
    Sharing a range is a diagnostic signal, not evidence of model independence.
    """
    proposal = deepcopy(proposal)
    _check_envelope(room, text, proposal, allow_status=True)
    if proposal["route"] != "write":
        return proposal
    names = room_pair(room, text)
    _catalog_goals(room, text, proposal, set(names), registered_rooms)
    if first is second:
        raise ValueError("repeated_detector")
    row = encode(room, text)
    if _spans(first, row) & _spans(second, row):
        return dict(proposal, route="stop", steps=[], preserve=[], abstained="matched_extra_target")
    return proposal
