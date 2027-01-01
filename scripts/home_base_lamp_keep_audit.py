"""Offline agreement accounting for one lamp power target plus an explicit hold.

Only pinned historical replies belong here. No clocks are advanced and no
review is turned into an approval, a signed score or a dispatchable command.
"""

from math import isfinite

import home_base_lamp_bridge as bridge
import home_base_lamp_turn_plan as lamp
from home_base_office_power import baseline, frame

from ldm import home_base as h
from ldm.mentor import keep_review, native_power


def _check(room, text, catalog, plan, names, registered_rooms):
    if (
        type(plan) is not dict
        or set(plan)
        != {"schema", "request_binding", "mode", "executed", "inference_ms", "route", "steps", "preserve"}
        or plan["schema"] != h.VERSION
        or plan["request_binding"] != lamp.binding(room, text, catalog)
        or plan["mode"] != "advice"
        or plan["executed"] is not False
        or type(plan["inference_ms"]) not in (int, float)
        or not isfinite(plan["inference_ms"])
        or plan["inference_ms"] < 0
        or type(plan["steps"]) is not list
        or type(plan["preserve"]) is not list
    ):
        raise ValueError("invalid_lamp_replay")
    if plan["route"] == "stop" and not plan["steps"] and not plan["preserve"]:
        return None
    if plan["route"] != "write" or len(plan["steps"]) != 1 or len(plan["preserve"]) != 1:
        raise ValueError("expected_one_power_one_hold")
    goals = bridge._goals(room, text, plan, names, registered_rooms)
    step = plan["steps"][0]
    if step["operation"] not in ("on", "off"):
        raise ValueError("expected_one_power_one_hold")
    return goals


def compare(room, text, catalog, first, second, request, reply, *, registered_rooms=()):
    """Count agreement on the same synthetic state, including the protected lamp."""
    names = bridge._targets(room, text)
    goals, repeated = (_check(room, text, catalog, plan, names, registered_rooms) for plan in (first, second))
    if (
        type(request) is not dict
        or set(request) != {"schema", "text", "lamps", "observed_at", "request_id"}
        or request["schema"] != keep_review.SCHEMA
        or frame(request["lamps"]) != baseline()
        or type(reply) is not dict
        or set(reply) != {"schema", "binding", "executed", "elapsed_ms", "pair", "blind"}
        or reply["schema"] != keep_review.SCHEMA
        or reply["binding"] != native_power._binding(request)
        or reply["executed"] is not False
        or type(reply["elapsed_ms"]) is not int
        or not 0 <= reply["elapsed_ms"] <= 15000
    ):
        raise ValueError("invalid_keep_archive")
    pair = reply["pair"]
    peer = bridge._opinion(text, names, dict(request, schema=native_power.SCHEMA, pair_only=True), pair)
    if pair["elapsed_ms"] > reply["elapsed_ms"]:
        raise ValueError("invalid_review_duration")
    independent = keep_review.agree(text, pair["evidence"], reply["blind"])
    if goals is None:
        return "no_proposal"
    if peer is None:
        return "pair_declined"
    if goals != peer:
        return "pair_disagreed"
    if independent is None:
        return "blind_declined"
    if repeated != goals:
        return "changed_on_repeat"
    if request["lamps"][independent.target][0] is independent.power:
        return "already_at_goal"
    return "agreed_change"
