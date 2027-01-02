"""Offline two-lamp assignment experiment. No intent or permission decisions.

A role can represent a lamp that must remain unchanged. No member is filled
from a fallback when route, ownership and action counts disagree.
"""

from __future__ import annotations

from dataclasses import astuple

import home_base_content_plan as plans
import home_base_matched_routes as routes
import home_base_readout as ridge
from home_base_prepare import encoded, sha

VERSION = "home.offline.lamp-members.v1"
MASKS = ("both", "first", "second")
POWER = ("off", "on")
ROLES = (*POWER, "preserve")
BANKS = (ROLES, MASKS, POWER)


def supports(frame):
    plans._check_frame(frame)
    return frame.kinds == ("lamp", "lamp") and all(
        set(values) == {"status", "off", "on", "preserve", "stop"} for values in frame.choices
    )


def freeze(examples, held, *, parent):
    if (
        not plans._pin(parent)
        or type(examples) is not tuple
        or not 2 <= len(examples) <= ridge.MAX_TRAIN // 2
        or type(held) is not tuple
        or not 1 <= len(held) <= ridge.MAX_ROWS
        or any(type(e) is not plans.Example for e in examples)
    ):
        raise ValueError("invalid_member_split")
    frames = tuple(e.frame for e in examples)
    if (
        not all(supports(f) for f in frames + held)
        or len({f.binding for f in frames + held}) != len(frames) + len(held)
        or {f.family for f in frames} & {f.family for f in held}
    ):
        raise ValueError("overlapping_or_invalid_members")
    for e in examples:
        plans._labels(e, "described")
        if any(v not in ROLES for v in e.roles):
            raise ValueError("unexpected_member_role")
    # The historical regression split can reuse a room, but never a prompt family.
    return sha(encoded([VERSION, BANKS, parent, [astuple(e) for e in examples], [astuple(f) for f in held]]))


def _key(contract, bank, name):
    return routes.head_key(contract, VERSION, "members", bank, name)


def train(examples, held, vectors, *, parent, contract):
    """Fit the operation and the affected set as separate targets on the same frames."""
    if contract != freeze(examples, held, parent=parent):
        raise ValueError("changed_member_training")
    whole, devices = plans._matrices(tuple(e.frame for e in examples), vectors)
    roles = tuple(role for e in examples for role in e.roles)
    masks = tuple(
        "second" if a == "preserve" else "first" if b == "preserve" else "both"
        for a, b in (e.roles for e in examples)
    )
    active = [i for i, value in enumerate(roles) if value in POWER]
    banks = []
    for i, (x, y) in enumerate(
        ((devices, roles), (whole, masks), (devices[active], [roles[k] for k in active]))
    ):
        if set(y) != set(BANKS[i]):
            raise ValueError("incomplete_member_training")
        banks.append(
            {
                name: ridge.fit(x, [int(a == name) for a in y], contract=_key(contract, i, name))
                for name in BANKS[i]
            }
        )
    return tuple(banks)


def predict(models, frames, vectors, *, contract):
    """Return the direct roles and the factorized roles for comparison only."""
    if (
        not plans._pin(contract)
        or type(models) is not tuple
        or len(models) != len(BANKS)
        or type(frames) is not tuple
        or not 1 <= len(frames) <= ridge.MAX_ROWS // 2
        or not all(supports(f) for f in frames)
    ):
        raise ValueError("invalid_member_request")
    whole, devices = plans._matrices(frames, vectors)
    flat, masks, power = (
        routes._winner(models[i], names, x, contract, VERSION, "members", i)
        for i, (names, x) in enumerate(zip(BANKS, (devices, whole, devices), strict=True))
    )
    return tuple(
        (frame.binding, contract, flat[2 * i : 2 * i + 2], _combine(mask, *power[2 * i : 2 * i + 2]))
        for i, (frame, mask) in enumerate(zip(frames, masks, strict=True))
    )


def _combine(mask, first, second):
    if mask == "first":
        return first, "preserve"
    if mask == "second":
        return "preserve", second
    if mask == "both":
        return first, second
    return None, None


def compare(room, text, route, record, *, variant, route_contract, member_contract):
    """Re-evaluate one unmodified whole-turn route. Reject any inconsistent plan."""
    frame = plans.frames.identify(room, text)
    if (
        not supports(frame)
        or not plans._pin(member_contract)
        or variant not in ("flat", "separate")
        or type(record) is not tuple
        or len(record) != 4
        or record[1] != member_contract
        or record[0] != frame.binding
        or any(
            type(pair) is not tuple or len(pair) != 2 or any(r not in (*ROLES, None) for r in pair)
            for pair in record[2:]
        )
    ):
        raise ValueError("invalid_member_record")
    plans.resolve(room, text, route, contract=route_contract)
    roles = record[2] if variant == "flat" else record[3]
    key = sha(encoded([VERSION, variant, route_contract, member_contract]))
    proposal = plans.Prediction(frame.binding, key, route.route, roles)
    return proposal, plans.resolve(room, text, proposal, contract=key)
