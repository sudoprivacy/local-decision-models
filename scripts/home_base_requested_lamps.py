"""Offline four-way role probe on the original 9B intent and scope features.

The low two bits correspond to the first and second mentioned lamp.
Only evaluate which lamps have new goals. No action or permission is produced.
"""

from __future__ import annotations

import math

import home_base_readout as linear
from home_base_pair_speech_audit import CHANNELS, channel
from home_base_prepare import encoded, sha

VERSION = "home.offline.requested_lamps.v1"
MASKS = (0, 1, 2, 3)
PRIMARY = "review"


def contract(digest, name, mask):
    if (
        type(digest) is not str
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or name not in CHANNELS
        or type(mask) is not int
        or mask not in MASKS
    ):
        raise ValueError("invalid_role_contract")
    return sha(encoded([VERSION, digest, name, mask]))


def fit(features, labels, *, name, digest):
    """One centered ridge column per possible set of newly requested targets."""
    x = channel(features, name)
    if (
        type(labels) not in (tuple, list)
        or len(labels) != len(x)
        or any(type(y) is not int for y in labels)
        or set(labels) != set(MASKS)
    ):
        raise ValueError("invalid_role_targets")
    return tuple(
        linear.fit(x, [int(y == m) for y in labels], contract=contract(digest, name, m)) for m in MASKS
    )


def choose(values):
    if (
        type(values) not in (tuple, list)
        or len(values) != len(MASKS)
        or any(type(s) not in (int, float) or not math.isfinite(s) for s in values)
    ):
        raise ValueError("invalid_role_scores")
    top = max(values)
    return values.index(top) if values.count(top) == 1 else None


def predict(features, heads, *, name, digest):
    x = channel(features, name)
    if type(heads) not in (tuple, list) or len(heads) != len(MASKS):
        raise ValueError("missing_role_head")
    columns = [head.margins(x, contract(digest, name, m)) for m, head in zip(MASKS, heads, strict=True)]
    return [choose(scores) for scores in zip(*columns, strict=True)]


def diagnose(room, text, trace, mask, expected):
    """Measure selected raw action votes, not the result of a control policy.

    Only the immediate changes are graded. No answer, instruction or proposed
    device identity is returned, even when the original route was withheld.
    """
    from home_base_counted_pair import questions
    from home_base_pair_speech import ARM
    from home_base_scope_prompt_replay import checked_decision

    if mask is not None and (type(mask) is not int or mask not in MASKS):
        raise ValueError("invalid_role_mask")
    batch = questions(room, text, arm=ARM)
    checked_decision(room, text, ARM, trace)
    objects = batch[1:-1]
    names = [q["state"]["指定对象"] for q in objects]

    def supported(op):
        return type(op) is str and (op in ("on", "off") or op.startswith("brightness:"))

    if (
        type(expected) is not dict
        or not set(expected) <= set(names)
        or any(
            not supported(op) or op not in objects[names.index(name)]["codes"]
            for name, op in expected.items()
        )
    ):
        raise ValueError("invalid_role_expectation")
    desired = sum(1 << i for i, name in enumerate(names) if name in expected)
    votes = trace["route"]["votes"][1:]
    if mask is None:
        return {"scope_match": False, "changes": "undecided"}
    selected = {
        name: vote[0] for i, (name, vote) in enumerate(zip(names, votes, strict=True)) if mask & (1 << i)
    }
    if not all(supported(op) for op in selected.values()):
        # One missing vote invalidates the whole set; never count it as two actions.
        selected.clear()
    if selected == expected:
        status = "exact"
    elif not selected:
        status = "missed"
    elif any(expected.get(k) != v for k, v in selected.items()):
        status = "wrong"
    else:
        status = "partial"
    return {"scope_match": desired == mask, "changes": status}
