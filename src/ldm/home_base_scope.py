"""Local consistency checks on proposed targets. Never choose or repair an action."""

from __future__ import annotations

import re
import unicodedata

from .home_base import Decision, Room, _references

# A numeric reference is evidence of the requested channel, not of the
# operation. Capture out-of-range values too so 12 can never turn into 2.
_NUMBER = r"[-+−]?(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
_CHANNEL = re.compile(
    rf"(?<![\d.零〇一二两三四五六七八九十百+−-])(?:第\s*)?({_NUMBER})\s*(?:路|号\s*(?:通道|接点|触点|回路)|个\s*(?:接点|触点))"
    rf"|(?:通道|接点|触点|回路)\s*(?:第\s*)?({_NUMBER})"
)
_ONE_TO_SIX = {s: str(i) for i, s in enumerate("一二三四五六", 1)} | {"两": "2"}


def _norm(s):
    return unicodedata.normalize("NFKC", s).casefold()


def _channels(text, room):
    # The trailing 2 in a device label is never a channel argument.
    for name in sorted((_norm(d.name) for d in room.devices), key=len, reverse=True):
        text = text.replace(name, " ")
    return [_ONE_TO_SIX.get(a or b, a or b) for a, b in _CHANNEL.findall(text)]


def target_conflict(room: Room, text: str, plan: Decision, registered_rooms: tuple[str, ...]):
    """Return a reason for abstention, never a replacement device or operation.

    Empty room metadata means only a single-room observation was available.
    The caller must not treat absence of a conflict as a grant.
    """
    if type(registered_rooms) is not tuple or any(
        type(n) is not str or not n.strip() or n != n.strip() or len(n) > 40 or not n.isprintable()
        for n in registered_rooms
    ):
        raise ValueError("invalid_site_rooms")
    current = _norm(room.name)
    names = {_norm(n) for n in registered_rooms}
    if len(names) != len(registered_rooms) or (names and current not in names):
        raise ValueError("ambiguous_or_missing_site_room")
    if plan.route not in ("write", "read", "inventory"):
        return None
    raw = _norm(text)
    if any(n in raw for n in names - {current}):
        return "room_conflict"
    if plan.route != "write":
        return None
    selectors = _channels(raw, room)
    contacts = [(name, op.split(":")[1]) for name, op in plan.steps if op.startswith(("open:", "close:"))]
    if selectors or contacts:
        # Avoid a misleading set comparison when two endpoint/channel pairings
        # matter. This interface cannot prove the correspondence for both.
        endpoints = [d for d in _references(room, text) if d.kind in ("panel", "relay")]
        if len(contacts) != 1 or len(endpoints) != 1:
            return "channel_conflict"
        name, number = contacts[0]
        if (
            name != endpoints[0].name
            or number not in {str(n) for n in endpoints[0].channels}
            or selectors != [number]
        ):
            return "channel_conflict"
    return None
