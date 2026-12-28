"""Measure joint lamp goals inside a single, synthetic preview turn.

The original preview is always returned intact. The second value is an
offline diagnostic, never a replacement for a denied request or a grant.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from . import (
    joint_preserve,
    joint_replay,
    local_teacher,
    nine_wire,
    office_preview,
    pair_coverage,
    power_review,
    preview_checks,
    preview_context,
    preview_joint,
    preview_levels,
)

CATALOG = tuple(nine_wire.LAMPS)


def _compare(text, ballot, alias, complete):
    # Only identical questions within this call share an answer. In particular
    # timing, speaker, inventory and the raw/alias views stay independent.
    @lru_cache(maxsize=24)
    def ask(system, message, schema_json, limit):
        return complete(system, message, json.loads(schema_json), limit)

    def once(system, message, schema, limit):
        return ask(system, message, json.dumps(schema, ensure_ascii=False), limit)

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            named = pool.submit(preview_joint._request, text, once)
            inventory = pool.submit(preview_joint._inventory, text, once)
            when = pool.submit(pair_coverage._category, text, once, preview_levels.WHEN, ["不限", "有要求"])
            context = pool.submit(joint_preserve.context_vote, text, CATALOG, once)
            power = power_review.power_check(text, CATALOG, once, explain=True)
            if (
                type(power) is not dict
                or set(power) != {"target", "power"}
                or type(power["power"]) is not bool
            ):
                return None
            pair = tuple(n for n in CATALOG if n in text)
            if power["target"] not in pair or len(pair) != 2:
                return None
            other = next(n for n in pair if n != power["target"])
            immediate = pool.submit(preview_context._immediate, text, pair, once)
            roles = preview_checks.check_unchanged(
                text, power["target"], power["power"], other, complete=once
            )
            evidence = dict(
                alias=alias,
                named=named.result(),
                inventory=inventory.result(),
                when=when.result() == "不限",
                roles=roles,
                power=power,
            )
            if context.result() != "普通" or immediate.result() is not True:
                return None
        goals = joint_preserve.compare(text, CATALOG, ballot, lambda _: evidence)
        if goals and preview_checks.check(text, alias, True, complete=once) == "verified":
            return goals
        return None
    finally:
        ask.cache_clear()


def evaluate(
    text, *, ballot_for, score=nine_wire._score, probe=office_preview._probe, complete=local_teacher._complete
):
    """Collect the original model evidence once. Never use replay data as a live answer."""
    if preview_levels.fits(text):
        raise ValueError("not_a_power_comparison")
    aliases = []
    purposes = []
    roots = []

    def observe(schema, observation, raw):
        if raw != text:
            raise ValueError("changed_utterance")
        answer = score(schema, observation, raw)
        if (
            answer.get("model") != nine_wire.MODEL
            or answer.get("mode") != "advice"
            or answer.get("executed") is not False
        ):
            raise ValueError("invalid_advice")
        if schema == "request.purpose":
            purposes.append((answer.get("purpose"), answer.get("operation")))
        return answer

    def track(kind, data):
        if kind != "nine":
            return probe(kind, data)
        if data != text or roots:
            raise ValueError("unexpected_turn")
        room = nine_wire.synthetic_room(text)
        root = nine_wire.run(text, score=observe, room_factory=lambda _: room)
        roots.append((root, room))
        if root["entry"] == "delegate" and root["result"]["action"] == "keep":
            root["synthetic_frame"] = room
        return root

    initial = office_preview._verified(text, track, on_unconfirmed=aliases.append)
    baseline = preview_context.check(text, initial, complete=complete)
    if not joint_replay.unresolved(baseline) or len(roots) != 1 or len(aliases) != 1 or len(purposes) != 1:
        return baseline, None
    root, room = roots[0]
    alias = aliases[0]
    if len(alias["保持原状"]) != 1:
        return baseline, None
    (step,) = alias["步骤"]
    target, power = step["设备"], step["动作"] == "on"
    (other,) = alias["保持原状"]
    if (
        root["entry"] != "delegate"
        or root["result"]["action"] != "clarify"
        or root["result"].get("target") != nine_wire.LAMPS[target]
        or baseline["9B"]["待确认目标"] != target
        or purposes[0]
        not in (("operate", "named_power"), ("operate", "primary_on" if power else "primary_off"))
        or not preview_checks.at_goal(room, target, not power, other)
    ):
        return baseline, None
    ballot = ballot_for(text)
    if joint_preserve.proposal(text, CATALOG, ballot) != {target: step["动作"], other: "preserve"}:
        return baseline, None
    return baseline, _compare(text, ballot, alias, complete)
