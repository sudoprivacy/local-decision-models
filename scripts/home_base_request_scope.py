"""Compare a frozen, local request-scope model with complete offline proposals.

Only the original user turn and its registered mentions enter the model.
A scope disagreement can withhold an existing suggestion. It cannot restore
a stopped operation, pick an action, or certify that a plan is correct.
"""

from __future__ import annotations

import unicodedata

import home_base_active_roles as roles
import home_base_room_spans as rooms
import home_base_target_spans as spans

from ldm import home_base as h

VERSION = "home.request.scope.audit.v1"


def encode(room, text):
    """Mark one or two references in mention order. A repeated name has one role."""
    row = rooms.encode(room, text)
    refs = h._references(room, text)
    if len(refs) not in (1, 2):
        raise ValueError("expected_named_scope")
    entries = {(lo, hi): refs.index(obj) for lo, hi, obj in h._reference_spans(room.devices, text)}
    symbols = list(row.symbols)
    first = {}
    for i, bounds in enumerate(row.offsets):
        if bounds in entries:
            position = entries[bounds]
            symbols[i] = 5 + position
            first.setdefault(position, i)
        elif symbols[i] == spans.DIGIT:
            symbols[i] = "零一二三四五六七八九"[unicodedata.decimal(text[bounds[0]])]
    # Pool both endpoints at the only name for single-device requests.
    return roles.Input(spans.Row(tuple(symbols), row.offsets), first[0], first[len(refs) - 1])


def named_scope(room, text, proposal):
    """Only evaluate a resolved, named write covering exactly its known references."""
    if type(proposal) is not h.Decision:
        raise ValueError("expected_resolved_decision")
    if proposal.route != "write":
        return None
    refs = h._references(room, text)
    if len(refs) not in (1, 2):
        return None
    names = tuple(d.name for d in refs)
    changed = {name for name, op in proposal.steps}
    if not changed or len(changed) != len(proposal.steps):
        raise ValueError("invalid_named_steps")
    if len(set(proposal.preserve)) != len(proposal.preserve) or changed.intersection(proposal.preserve):
        raise ValueError("invalid_preserved_targets")
    if changed.union(proposal.preserve) != set(names):
        # Whole-room and exception groups fall outside this comparison.
        return None
    return sum(1 << i for i, name in enumerate(names) if name in changed)


def reviewed(room, text, proposal, head):
    mask = named_scope(room, text, proposal)
    if mask is None:
        return proposal
    (scores,) = head.predict([encode(room, text)])
    scope = roles.choice(scores)
    if scope is not None and scope != mask:
        return h.Decision("stop")
    return proposal
