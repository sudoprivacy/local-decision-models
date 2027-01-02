"""Local consistency checks on proposed targets. Never choose or repair an action."""

from __future__ import annotations

import re
import unicodedata

from .home_base import Decision, Room, _reference_spans, _references

# A numeric reference is evidence of the requested channel, not of the
# operation. Capture out-of-range values too so 12 can never turn into 2.
_NUMBER = r"[-+−]?(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
_CONTACT = r"(?:通道|接点|触点|回路)"
_CHANNEL = re.compile(
    rf"(?<![\d.零〇一二两三四五六七八九十百+−-])(?:第\s*)?({_NUMBER})\s*(?:路|[号个]\s*{_CONTACT})"
    rf"|{_CONTACT}\s*(?:第\s*)?({_NUMBER})"
)
# A count does not identify any channel. Consume a possible ordinal prefix
# together with the number so that 第 2 个 cannot be read as a bare count.
_COUNT = re.compile(
    rf"(?P<ordinal>第\s*)?(?:{_NUMBER}|几)\s*个\s*{_CONTACT}"
    rf"|{_CONTACT}\s*{_NUMBER}\s*个|两\s*路"
)
_ONE_TO_SIX = {s: str(i) for i, s in enumerate("一二三四五六", 1)} | {"两": "2"}


def _norm(s):
    return unicodedata.normalize("NFKC", s).casefold()


def _channel_evidence(text, room):
    # The trailing 2 in a device label is never a channel argument.
    for name in sorted((_norm(d.name) for d in room.devices), key=len, reverse=True):
        text = text.replace(name, " ")
    # Do not let a number bind across a removed quantity. Keep any independent
    # selectors for diagnostics, but abstain on the entire ambiguous request.
    counted = False

    def mask(match):
        nonlocal counted
        if match["ordinal"]:
            return match[0]
        counted = True
        return "\0"

    addressed = _COUNT.sub(mask, text)
    return [_ONE_TO_SIX.get(a or b, a or b) for a, b in _CHANNEL.findall(addressed)], counted


def _channels(text, room):
    return _channel_evidence(text, room)[0]


def _paired_channels(room, text, plan):
    """Require an explicit, local selector for each of two distinct endpoints.

    This checks address consistency only, with no inference of action verbs or
    cancellation. A preserved endpoint still needs its own unambiguous mention.
    """
    if _channel_evidence(_norm(text), room)[1]:
        return False
    mentions = _reference_spans(room.devices, text)
    if len(mentions) != 2 or any(d.kind not in ("panel", "relay") for _, _, d in mentions):
        return False
    devices = {d.name for _, _, d in mentions}
    changed = dict(plan.steps)
    if (
        len(devices) != 2
        or len(plan.steps) + len(plan.preserve) != 2
        or not changed
        or set(changed) | set(plan.preserve) != devices
    ):
        return False
    # Mask names before counting channel numbers or backlights. Work on the
    # original offsets, normalizing only the text between registered names.
    start, end, _ = mentions[0]
    next_start, next_end, _ = mentions[1]
    parts = [_norm(text[:start]), _norm(text[end:next_start]), _norm(text[next_end:])]
    selectors = [m for chunk in parts for m in _CHANNEL.finditer(chunk)]
    if len(selectors) + sum(p.count("背光") for p in parts) != 2:
        return False
    if not selectors or not re.search(r"[，,。;；、]|和|以及|再|同时|另外|并", parts[1]):
        return False
    for (_, _, device), part in zip(mentions, parts[1:], strict=True):
        local = part.lstrip().removeprefix("的").lstrip()
        op = changed.get(device.name)
        if local.startswith("背光"):
            if op is not None and op not in ("backlight_on", "backlight_off"):
                return False
            continue
        token = _CHANNEL.match(local)
        if not token:
            return False
        raw = token[1] or token[2]
        n = _ONE_TO_SIX.get(raw, raw)
        if n not in {str(c) for c in device.channels}:
            return False
        if op is not None and op not in ("open:" + n, "close:" + n):
            return False
        # Exclude malformed suffixes and abbreviated lists such as 通道1/2.
        rest = local[token.end() :].lstrip()
        # A separate clause counting tasks does not enumerate channels.
        count = re.match(
            r"[,;。]\s*(?:(?:第\s*)?(?:\d+|[一二两三四五六]+)\s*[件项]"
            r"|[2两二]\s*次\s*(?:动作|操作)\s*(?=都|均|全|一并))",
            rest,
        )
        if not count and re.match(r"(?:[.,、和及至到/+-]\s*)?(?:第\s*)?" + _NUMBER, rest):
            return False
    return True


def target_conflict(
    room: Room, text: str, plan: Decision, registered_rooms: tuple[str, ...], *, paired_channels=False
):
    """Return a reason for abstention, never a replacement device or operation.

    Empty room metadata means only a single-room observation was available.
    The caller must not treat absence of a conflict as a grant.
    """
    if type(paired_channels) is not bool:
        raise ValueError("invalid_channel_mode")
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
    selectors, counted = _channel_evidence(raw, room)
    if counted:
        return "channel_conflict"
    contacts = [(name, op.split(":")[1]) for name, op in plan.steps if op.startswith(("open:", "close:"))]
    if selectors or contacts:
        endpoints = [d for d in _references(room, text) if d.kind in ("panel", "relay")]
        if paired_channels and len(endpoints) == 2:
            return None if _paired_channels(room, text, plan) else "channel_conflict"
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
