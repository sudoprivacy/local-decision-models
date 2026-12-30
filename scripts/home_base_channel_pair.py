"""Adapt a verified channel-preview kit to the office's synthetic two-lamp protocol.

Only local trials. Never accept a command, observation, call target, or model
selection from the wire. The original host independently checks both goals.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy

import home_base_channel_preview as channel
from home_base_counted_preview import ROOM, record
from home_base_lamp_bridge import IncompleteValues, _check_envelope, _goals
from home_base_pair_verdict import room_pair
from home_base_prepare import encoded, sha

VERSION = "home.preview.channel-pair.v2"
BUNDLE_VERSION = "home.preview.bundle-pair.v1"


def identity(kit, referee):
    """Pin the protocol, kit and supplemental classifier together at both ends."""
    for value in (kit, referee):
        if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("invalid_preview_digest")
    return sha(encoded([VERSION, kit, referee]))


def bundle_identity(pin):
    """Separate the planner bundle's socket from legacy kit/referee sockets."""
    if type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("invalid_preview_digest")
    return sha(encoded([BUNDLE_VERSION, pin]))


def propose(text, names, submit):
    if names != room_pair(ROOM, text):
        raise ValueError("different_preview_targets")
    row = dict(record(text), registered_rooms=[ROOM.name])
    before = encoded(row)
    result = submit(row)
    if (
        encoded(row) != before
        or type(result) is not dict
        or set(result) != {"trial", "plan", "channel_consensus"}
        or result["trial"] != channel.alternative.VERSION
        or result["channel_consensus"] is not False
    ):
        raise ValueError("wrong_channel_preview")
    return _project(text, names, deepcopy(result["plan"]))


def propose_bundle(text, names, submit):
    """Project one verified lamp-only result without accepting a room from the host."""
    from home_base_contact_preview import SCOPE_VERSION

    if names != room_pair(ROOM, text):
        raise ValueError("different_preview_targets")
    row = dict(record(text), registered_rooms=[ROOM.name])
    before = encoded(row)
    result = submit(row)
    if (
        encoded(row) != before
        or type(result) is not dict
        or set(result) != {"trial", "plan", "record", "review_ms", "paired_contacts", "direction_check"}
        or result["trial"] != SCOPE_VERSION
        or result["record"] != sha(before)
        or result["paired_contacts"] is not False
        or result["direction_check"] != "outside"
        or type(result["review_ms"]) not in (int, float)
        or not 0 <= result["review_ms"] < math.inf
    ):
        raise ValueError("wrong_bundle_preview")
    try:
        return _project(text, names, deepcopy(result["plan"]))
    except IncompleteValues:
        # The worker did answer. Decline the complete turn instead of closing
        # its socket or displaying a partial, immediate goal.
        return {"declined": "invalid_amount"}


def _project(text, names, plan):
    _check_envelope(ROOM, text, plan, allow_status=True)
    if plan["route"] == "mentor":
        # The handoff carries no proposed action, device or time. Only a host
        # built for this protocol can interpret it, using the original text.
        return {"route": "mentor"}
    if plan["route"] != "write":
        return None
    # The legacy office protocol can only display one brightness level and
    # no color changes. Never reduce a richer plan to a supported subset.
    steps = plan["steps"]
    if any(s["operation"] not in ("on", "off", "brightness") for s in steps):
        return None
    if sum(s["operation"] == "brightness" for s in steps) > 1:
        return None
    goals = _goals(ROOM, text, plan, set(names), (ROOM.name,))
    ordered = [s["device"] for s in steps] + plan["preserve"]
    return [[n, goals[n]["op"], goals[n]["value"]] for n in ordered]
