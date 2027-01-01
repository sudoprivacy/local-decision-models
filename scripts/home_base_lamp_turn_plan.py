"""Project the offline four-lamp study through the existing Yeelight plan checks.

A model-selected brightness role needs one unambiguous device-bound value.
A stop, a missing role, or any extra target withholds the whole proposal.
No clock, scheduler, credentials or gateway are available here.
"""

from __future__ import annotations

import hashlib
import json
import math

from home_base_lamp_mentions import ROLES, questions
from home_base_values import covered

from ldm import home_base as h
from ldm import home_base_yeelight as yeelight


def binding(room, text, catalog):
    prompts = questions(text, catalog)
    # Physical discovery and the model input need not have the same order.
    # Bind both orders below, and join predictions strictly by lamp name.
    if type(room) is not h.Room or {d.name for d in room.devices if d.kind == "lamp"} != set(catalog):
        raise ValueError("different_lamp_catalog")
    body = json.dumps(
        ["offline.lamp.turn.v1", h.digest(room, text), prompts], ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(body.encode()).hexdigest()


def _decide(room, text, catalog, roles):
    stop = h.Decision("stop")
    by_name = {n: ROLES[v] for n, v in zip(catalog, roles, strict=True) if v}
    items = h.questions(room, text)[1:]
    if (
        len(items) != 2
        or len(by_name) != 2
        or set(by_name) != {q["state"]["指定对象"] for q in items}
        or "stop" in by_name.values()
        or list(by_name.values()).count("level") > 1
    ):
        return stop
    options = []
    for q in items:
        code = by_name[q["state"]["指定对象"]]
        if code == "level":
            choices = [v for v in q["codes"] if v.startswith("brightness:")]
            if len(choices) != 1:
                return stop
            code = choices[0]
        if code not in q["codes"]:
            return stop
        options.append(code)
    active = sum(v != "preserve" for v in options)
    if not active:
        return stop
    plan = h.resolve(room, text, ["pair" if active == 2 else "one", *options])
    if not covered(room, text, plan):
        return stop
    return plan


def advise(room, text, catalog, roles, *, now, expected_binding, elapsed_ms, registered_rooms=()):
    if (
        type(now) is not bool
        or type(roles) is not tuple
        or len(roles) != 4
        or any(type(v) is not int or not 0 <= v < len(ROLES) for v in roles)
        or type(elapsed_ms) not in (int, float)
        or not math.isfinite(elapsed_ms)
        or elapsed_ms < 0
    ):
        raise ValueError("invalid_shadow_prediction")
    request = binding(room, text, catalog)
    if request != expected_binding:
        raise ValueError("mismatched_lamp_turn")
    result = _decide(room, text, catalog, roles) if now else h.Decision("stop")
    return yeelight._proposal(room, text, result, elapsed_ms, registered_rooms, h.VERSION, request)
