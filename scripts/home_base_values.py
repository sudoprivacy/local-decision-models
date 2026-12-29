"""Check typed values against a whole local proposal. No intent parsing or dispatch."""

from __future__ import annotations

import re

from ldm import home_base as h

# This is a coverage check, not another number parser. Unsupported forms
# must not disappear just because they did not become an option for the 9B.
_UNIT_END = re.compile(r"[%％]|(?<=\d)\s*(?:[kKKＫｋ]|开尔文)")
_VALUE_KIND = {"brightness": ("lamp", "%"), "kelvin": ("lamp", "K"), "position": ("curtain", "%")}


def _sources(room, text):
    """Group literal arguments by the preceding mention, preserving original offsets."""
    mentions = h._reference_spans(room.devices, text)
    start = 0
    owner = None
    result = []
    for lo, hi, device in (*mentions, (len(text), len(text), None)):
        part = text[start:lo]
        literals = list(h._UNIT.finditer(part))
        if {m.end() for m in literals} != {m.end() for m in _UNIT_END.finditer(part)}:
            return None
        for m in literals:
            # Reject partial values such as the 2 in "1e2%" or "1,2%".
            if re.search(r"(?:[+＋−－-]|\d[.,，．eE/])\s*$", part[: m.start()]):
                return None
            result.append((owner, ("%" if m[2] in ("%", "％") else "K", int(m[1]))))
        start = hi
        owner = device.name if device else None
    return result


def covered(room, text, decision):
    """Only withhold inconsistent writes. Never infer a replacement operation.

    The caller has already resolved mentions and type-checked operations.
    A preserved target may have an earlier, superseded value. Group goals
    may instead use one explicit value shared by every changing lamp.
    """
    if decision.route != "write":
        return True
    known = {d.name: d for d in room.devices}
    values = {}
    for name, code in decision.steps:
        operation, _, value = code.partition(":")
        if operation in _VALUE_KIND:
            kind, unit = _VALUE_KIND[operation]
            if name not in known or known[name].kind != kind or code not in h._choices(known[name], text):
                return False
            values[name] = (unit, int(value))
    sources = _sources(room, text)
    if sources is None:
        return False
    if not sources:
        return not values
    supplied = {arg for _, arg in sources}
    goals = set(values.values())
    if not goals <= supplied:
        return False
    if len(sources) == 1 and len(values) == len(decision.steps) and len(values) > 1:
        return goals == supplied
    refs = {d.name for d in h._references(room, text)}
    if set(dict(decision.steps)) - refs:
        # A group with only one unmentioned lamp still has group semantics.
        return len(sources) == 1 and goals == supplied and len(values) == len(decision.steps)
    seen = set()
    for name, arg in sources:
        if name is None:
            if len(refs) != 1:
                return False
            name = next(iter(refs))
        if name in decision.preserve:
            continue
        if values.get(name) != arg:
            return False
        seen.add(name)
    return seen == set(values)


def proposal_covered(room, text, plan):
    """Inspect a resolved offline proposal, never a raw model or gateway request."""
    if type(plan) is not dict or type(plan.get("route")) is not str:
        raise ValueError("invalid_bound_advice")
    if plan["route"] != "write":
        return True
    steps = []
    for item in plan["steps"]:
        op = item["operation"]
        if op in _VALUE_KIND:
            if type(item.get("value")) is not int:
                return False
            op += ":" + str(item["value"])
        elif "value" in item:
            return False
        steps.append((item["device"], op))
    return covered(room, text, h.Decision("write", tuple(steps), tuple(plan["preserve"])))
