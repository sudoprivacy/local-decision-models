"""Check typed values against a whole local proposal. No intent parsing or dispatch."""

from __future__ import annotations

import re

from ldm import home_base as h

# This is a coverage check, not another number parser. Unsupported forms
# must not disappear just because they did not become an option for the 9B.
_UNIT_END = re.compile(r"[%％]|(?<=\d)\s*(?:[kKKＫｋ]|开尔文)")
# Spoken ratios are not yet typed choices. Never let a plain on/off vote
# silently replace the requested magnitude. Device names are excluded below.
_UNSUPPORTED_RATIO = re.compile(r"一半|半亮|半开")
_TENTHS = re.compile(r"([零〇一二两三四五六七八九十半点.．\d]+)\s*成([半零〇一二两三四五六七八九十\d]*)")
_PERCENT = (
    {str(i): 10 * i for i in range(1, 11)}
    | {k: 10 * i for i, k in enumerate("一二三四五六七八九十", 1)}
    | {"两": 20}
)
_VALUE_KIND = {"brightness": ("lamp", "%"), "kelvin": ("lamp", "K"), "position": ("curtain", "%")}
_HAN = "零一二三四五六七八九"
_PERCENT_WORDS = (
    {i: word for i, word in enumerate(_HAN)}
    | {
        tens * 10 + ones: ("" if tens == 1 else _HAN[tens]) + "十" + (_HAN[ones] if ones else "")
        for tens in range(1, 10)
        for ones in range(10)
    }
    | {100: "一百"}
)


def _restated_percent(part, literals):
    """Compare with the digits already present in this mention, never supply a new value."""
    if part.count("百分之") != 1 or len(literals) != 1 or literals[0][2] not in ("%", "％"):
        return False
    word = _PERCENT_WORDS.get(int(literals[0][1]))
    if word is None:
        return False
    # A prefix must not validate a longer number, a fraction or an approximate value.
    after = part.partition("百分之")[2].lstrip()
    return re.match(rf"{word}(?=$|[，,。；;、！!？?（）()即])", after) is not None


def _sources(room, text):
    """Group literal arguments by the preceding mention, preserving original offsets."""
    mentions = h._reference_spans(room.devices, text)
    start = 0
    owner = None
    result = []
    for lo, hi, device in (*mentions, (len(text), len(text), None)):
        part = text[start:lo]
        if _UNSUPPORTED_RATIO.search(part):
            return None
        literals = list(h._UNIT.finditer(part))
        if "百分之" in part and not _restated_percent(part, literals):
            return None
        # Only accept a repeated ratio when the SAME target also carries
        # the equivalent, representable percent. Never add a numeric choice.
        for match in _TENTHS.finditer(part):
            pct = _PERCENT.get(match[1])
            if match[2] or pct is None or not any(m[2] in ("%", "％") and int(m[1]) == pct for m in literals):
                return None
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
