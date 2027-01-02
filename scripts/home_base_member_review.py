"""Offline comparison for two *independently nominated* lamp members.

The scorer has no expected operations, mutating endpoint or authority. Both
whole-turn reviews must still be run by the caller. A quotation cannot select
a pair, resolve a conflict, change an explicit clarification or grant access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PAIR = re.compile(r"([^,，。;；!！?？\r\n]+)[,，]([^,，。;；!！?？\r\n]+[。!！]?)")
_FIELDS = {"mode", "model", "lamp_name", "power_before", "inference_ms", "executed", "model_action"}
_ACTIONS = ("turn_on", "turn_off", "keep", "clarify", "unsupported")


def _mentions(raw, names):
    # Enumerate overlaps too. An ambiguous registered name makes the cut ineligible.
    return [name for name in names for _ in re.finditer(f"(?={re.escape(name)})", raw)]


def excerpts(text, names):
    """Return verbatim substrings only. Never parse verbs or invent subjects."""
    if type(text) is not str or not 1 <= len(text) <= 512:
        return {}
    match = _PAIR.fullmatch(text)
    if not match or not names or any(type(n) is not str or not n.strip() for n in names):
        return {}
    parts = {}
    for raw in match.groups():
        hits = _mentions(raw, names)
        if len(hits) != 1 or hits[0] in parts:
            return {}
        parts[hits[0]] = raw
    # A name spanning the cut must not disappear when split.
    if sorted(_mentions(text, names)) != sorted(parts):
        return {}
    return parts


def _vote(ask, member, state, words):
    value = ask(member, state, words)
    if (
        type(value) is not dict
        or set(value) != _FIELDS
        or value["mode"] != "advice"
        or value["model"] != "home-decision-9b"
        or value["executed"] is not False
        or value["power_before"] is not state
        or value["lamp_name"] != member
        or type(value["inference_ms"]) is not int
        or not 0 <= value["inference_ms"] <= 15_000
        or value["model_action"] not in _ACTIONS
    ):
        raise ValueError("invalid_member_recording")
    return value.copy()


def _after(row):
    action = row["model_action"]
    if action == "keep":
        return row["power_before"]
    if action in ("turn_on", "turn_off"):
        return action == "turn_on"
    return None


@dataclass(frozen=True, repr=False)
class Comparison:
    source: str
    whole: dict
    quotes: dict

    def opinion(self, name):
        """Use only unedited recorded responses. A rejection supplies no actionable reply."""
        if self.source == "whole":
            return self.whole[name].copy()
        if self.source == "both_quotes":
            return self.quotes[name].copy()
        raise ValueError("unresolved_member_review")


def compare(text, before, members, ask):
    """Measure a candidate member protocol inside an isolated recording replay.

    'unsupported' alone is not a vote. A separately scored pair of exact
    excerpts can be studied only when *both* excerpt opinions are concrete and
    every concrete whole-sentence opinion agrees. The caller still compares
    both members against both complete plans, even if no change is needed.
    """
    members = tuple(members)
    if (
        type(before) is not dict
        or len(before) != 4
        or type(text) is not str
        or not 1 <= len(text) <= 512
        or any(type(n) is not str or not n.strip() or type(b) is not bool for n, b in before.items())
        or len(set(members)) != 2
        or len(members) != 2
        or not set(members) <= before.keys()
    ):
        raise ValueError("invalid_member_context")
    whole = {n: _vote(ask, n, before[n], text) for n in members}
    if any(v["model_action"] == "clarify" for v in whole.values()):
        return Comparison("clarify", whole, {})
    if all(_after(v) is not None for v in whole.values()):
        return Comparison("whole", whole, {})
    parts = excerpts(text, before)
    if set(parts) != set(members):
        return Comparison("ambiguous", whole, {})
    votes = {n: _vote(ask, n, before[n], parts[n]) for n in members}
    if any(_after(v) is None for v in votes.values()):
        return Comparison("incomplete", whole, votes)
    if any(_after(whole[n]) is not None and _after(votes[n]) != _after(whole[n]) for n in members):
        return Comparison("conflict", whole, votes)
    return Comparison("both_quotes", whole, votes)
