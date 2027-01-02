"""Offline experiment on false rejections of preserved channels.

Replay only proposals the existing selector rejected, with aggregate results.
No change to the production validator and no plan or authority returned.
"""

from __future__ import annotations

import re
from collections import Counter

import home_base_mixed_intent as intent

from ldm import home_base as h
from ldm.home_base_scope import _CHANNEL, _NUMBER, _ONE_TO_SIX, _channel_evidence, _norm, target_conflict


def _attribution(room, text, decision, rooms):
    if (
        decision.route != "write"
        or len(decision.steps) != 1
        or len(decision.preserve) != 1
        or _channel_evidence(_norm(text), room)[1]
        or target_conflict(room, text, decision, rooms, paired_channels=True) != "channel_conflict"
        or not intent.covered(room, text, decision)
    ):
        return None
    ((name, operation),) = decision.steps
    (saved,) = decision.preserve
    mentions = h._reference_spans(room.devices, text)
    if name == saved or len(mentions) != 2 or {d.name for _, _, d in mentions} != {name, saved}:
        return None
    # Each clause must name one device. Never carry a number across the separator.
    start, end, left = mentions[0]
    other_start, other_end, right = mentions[1]
    middle = _norm(text[end:other_start])
    parts = re.split(r"[,;。]", middle)
    if len(parts) != 2:
        return None
    before = _norm(text[:start])
    after = _norm(text[other_end:])
    chunks = (before, *parts, after)
    if any("背光" in s for s in chunks) or sum(len(_CHANNEL.findall(s)) for s in chunks) != 1:
        return None
    switches = {"panel", "relay"}
    winner = left if left.name == name else right
    held = right if left.name == name else left
    if held.kind not in switches:
        return None
    if winner.kind in switches:
        # No channel is being modified on the other, wholly preserved device.
        source = winner
        category = "whole_endpoint"
    elif winner.kind in {"lamp", "curtain"}:
        source = held
        category = "named_channel"
        if operation == "status" or operation not in h._choices(winner, text):
            return None
    else:
        return None
    part = parts[0] if source is left else after
    arg = part.lstrip().removeprefix("的").lstrip()
    token = _CHANNEL.match(arg)
    if token is None:
        return None
    raw = token[1] or token[2]
    n = _ONE_TO_SIX.get(raw, raw)
    if n not in {str(c) for c in source.channels}:
        return None
    # Reject shorthand lists, ranges and malformed fractional addresses.
    rest = arg[token.end() :].lstrip()
    # A request may end with an address. In that order require content
    # before the named device in the same clause, not just a bare number.
    prefix = before if source is left else parts[1]
    if not rest and not prefix.strip():
        return None
    if re.match(r"(?:[.,、和及与至到/+-]\s*)?(?:第\s*)?" + _NUMBER, rest):
        return None
    if source is winner and operation not in ("open:" + n, "close:" + n):
        return None
    return category


def compare(rows):
    """Measure the effect on one original set of offline question scores.

    Input rows contain room, text, labelled decision, room registry and
    a frozen standard receipt. Labels never enter the attribution check.
    Report both matched and mismatched proposals newly admitted in replay.
    """
    seen = set()
    counts = Counter()
    changes = {}
    for room, text, expected, rooms, trace in rows:
        if type(expected) is not h.Decision:
            raise ValueError("expected_private_answer")
        key = intent.turn.binding(room, text)
        if key in seen:
            raise ValueError("duplicate_intent_case")
        seen.add(key)
        raw = intent._rebuild(room, text, trace, False)
        checked = intent._protocol(room, text, raw, rooms)
        reason = _attribution(room, text, raw, rooms)
        if reason:
            if checked != h.Decision("stop"):
                raise ValueError("expected_blocked_channel")
            intent._statistics(changes.setdefault(reason, Counter()), expected, checked, raw)
        intent._statistics(counts, expected, checked, raw if reason else checked)
    if not counts:
        raise ValueError("empty_channel_study")
    return {"total": dict(counts), "changes": {k: dict(v) for k, v in changes.items()}}
