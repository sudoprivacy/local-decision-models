"""Check a private 9B two-lamp proposal against the office review contract.

Offline only. The two inputs have separate provenance and must be pinned by
the caller. Neither a matching digest nor agreement is permission to act.
This module does not load a field key, sign a result or initiate a request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import home_base_pair_shadow as shadow
import home_base_turn as turn
from home_base_values import covered

from ldm import home_base as h
from ldm.home_base_scope import target_conflict
from ldm.mentor import native_power, nine_wire
from ldm.mentor.pair_evaluation import _validate_goals
from ldm.mentor.preview import _bound_values
from ldm.mentor.privacy import Plan, Step


class IncompleteValues(ValueError):
    """The proposed plan cannot account for all amounts in the request."""


@dataclass(frozen=True)
class Comparison:
    """One shadow observation. Never return an executable vote."""

    route: str
    agreement: str
    shape: str | None = None
    dark_level_target: bool = False


def _targets(room, text):
    # The office pair protocol has exactly four registered lamp aliases.
    # Require the caller to supply the same registry, regardless of row order.
    if {d.name for d in room.devices if d.kind == "lamp"} != nine_wire.LAMPS.keys():
        raise ValueError("unexpected_office_lamps")
    names = h._references(room, text)
    if len(names) != 2 or any(d.kind != "lamp" for d in names):
        raise ValueError("expected_two_named_lamps")
    return {d.name for d in names}


def _check_envelope(room, text, proposal, *, allow_status=False, counted=False, level_counts=False):
    if type(counted) is not bool or type(level_counts) is not bool or (level_counts and not counted):
        raise ValueError("invalid_review_mode")
    if counted:
        import home_base_counted_pair as interface

        if level_counts:
            interface = interface.LevelCounts
    else:
        interface = turn
    fields = {"schema", "mode", "executed", "request_binding", "route", "steps", "preserve", "inference_ms"}
    if (
        type(proposal) is not dict
        or set(proposal) not in (fields, fields | {"abstained"})
        or proposal["schema"] != interface.VERSION
        or proposal["mode"] != "advice"
        or proposal["executed"] is not False
        or type(proposal["inference_ms"]) is not int
        or proposal["inference_ms"] < 0
        or proposal["request_binding"] != interface.binding(room, text)
        or type(proposal["steps"]) is not list
        or type(proposal["preserve"]) is not list
        or (
            proposal["route"] not in ("write", "stop", "mentor")
            and not (allow_status and proposal["route"] == "read")
        )
    ):
        raise ValueError("invalid_bound_advice")
    if "abstained" in proposal and (
        proposal["route"] != "stop" or type(proposal["abstained"]) is not str or not proposal["abstained"]
    ):
        raise ValueError("invalid_abstention")
    if proposal["route"] == "read":
        names = shadow.room_pair(room, text)
        if (
            proposal["preserve"]
            or len(proposal["steps"]) != 2
            or any({"device": name, "operation": "status"} not in proposal["steps"] for name in names)
        ):
            raise ValueError("invalid_pair_status")
    elif proposal["route"] != "write" and (proposal["steps"] or proposal["preserve"]):
        raise ValueError("unexpected_actions")


def _catalog_goals(room, text, proposal, names, registered_rooms):
    steps = proposal["steps"]
    keep = proposal["preserve"]
    if not steps or len(steps) + len(keep) != 2 or any(type(k) is not str for k in keep):
        raise ValueError("incomplete_pair")
    result = {k: {"op": "preserve", "value": None} for k in keep}
    original = []
    for item in steps:
        if type(item) is not dict or type(item.get("device")) is not str:
            raise ValueError("invalid_step")
        name = item["device"]
        op = item.get("operation")
        value = item.get("value")
        if op == "brightness" and set(item) == {"device", "operation", "value"} and type(value) is int:
            action, code = "bright", f"brightness:{value}"
        elif op in ("on", "off") and set(item) == {"device", "operation"}:
            action = code = op
        else:
            raise ValueError("unsupported_pair_operation")
        if name not in names or name in result:
            raise ValueError("unmatched_target")
        original.append((name, code))
        result[name] = {"op": action, "value": value}
    if set(result) != names:
        raise ValueError("incomplete_pair")
    _validate_goals(text, result)
    intent = h.Decision("write", tuple(original), tuple(keep))
    if target_conflict(room, text, intent, registered_rooms):
        raise ValueError("conflicting_room")
    if not covered(room, text, intent):
        raise IncompleteValues("value_coverage_conflict")
    return result


def _amount_view(room, text, plan):
    """Exclude paired list indices from numeric coverage, never from either model's input.

    This is only a type check for the two-lamp power fixture. No decision about
    which step survived a correction is derived from an ordinal or its order.
    """
    if len(plan.steps) != 1 or plan.steps[0].action not in ("on", "off") or len(plan.preserve) != 1:
        return text
    indices = list(re.finditer(r"第([0-9]+)项(?!目)", text))
    if len(indices) != 2 or {m[1] for m in indices} != {"1", "2"}:
        return text
    mentions = h._reference_spans(room.devices, text)
    if len(mentions) != 2 or mentions[0][2] == mentions[1][2] or mentions[-1][1] > indices[0].start():
        return text
    # Preserve boundaries, including the ordinal marker. Unrelated numbers,
    # time units and ratios still have to pass the original value checks.
    chars = list(text)
    for match in indices:
        chars[match.start(1)] = " "
    return "".join(chars)


def _goals(room, text, proposal, names, registered_rooms):
    result = _catalog_goals(room, text, proposal, names, registered_rooms)
    keep = proposal["preserve"]
    projected = [
        Step(nine_wire.LAMPS[name], item["op"], item["value"])
        for name, item in result.items()
        if item["op"] != "preserve"
    ]
    plan = Plan(tuple(projected), frozenset(nine_wire.LAMPS[k] for k in keep))
    if not _bound_values(_amount_view(room, text, plan), plan):
        raise IncompleteValues("unbound_or_missing_value")
    return result


def _opinion(text, names, request, reply):
    # These are historical packets. Check correlation and shape, never
    # pretend the captured timestamp is a new observation.
    if (
        type(request) is not dict
        or set(request) != {"schema", "request_id", "observed_at", "text", "lamps", "pair_only"}
        or request["schema"] != native_power.SCHEMA
        or request["pair_only"] is not True
        or request["text"] != text
        or type(request["request_id"]) is not str
        or len(request["request_id"]) != 32
        or any(c not in "0123456789abcdef" for c in request["request_id"])
        or type(request["observed_at"]) is not str
        or datetime.fromisoformat(request["observed_at"]).tzinfo is None
        or type(request["lamps"]) is not dict
        or request["lamps"].keys() != nine_wire.LAMPS.keys()
    ):
        raise ValueError("invalid_review_request")
    for row in request["lamps"].values():
        if (
            type(row) is not list
            or len(row) != 3
            or type(row[0]) is not bool
            or type(row[1]) is not int
            or not 1 <= row[1] <= 100
            or type(row[2]) is not int
            or not 1000 <= row[2] <= 10000
        ):
            raise ValueError("invalid_lamp_sample")
    if (
        type(reply) is not dict
        or set(reply)
        != {"schema", "request_id", "observed_at", "binding", "evidence", "review", "executed", "elapsed_ms"}
        or any(reply[k] != request[k] for k in ("schema", "request_id", "observed_at"))
        or reply["executed"] is not False
        or reply["review"] is not None
        or type(reply["elapsed_ms"]) is not int
        or not 0 <= reply["elapsed_ms"] <= 15000
        or reply["binding"] != native_power._binding(request)
    ):
        raise ValueError("invalid_review_reply")
    proof = reply["evidence"]
    if type(proof) is not dict or proof.get("source") != "independent_pair":
        raise ValueError("invalid_pair_evidence")
    if set(proof) == {"source", "reason"} and proof["reason"] in (
        "location",
        "scope",
        "order",
        "not_immediate",
        "incomplete",
    ):
        return None
    if set(proof) != {"source", "goals"}:
        raise ValueError("invalid_pair_evidence")
    goals = proof["goals"]
    _validate_goals(text, goals)
    if goals.keys() != names:
        raise ValueError("unmatched_opinion")
    return goals


def compare(room, text, proposal, request, reply, *, registered_rooms=(), counted_review=None):
    """Measure full agreement, including unchanged lamps, without selecting a fallback."""
    single = type(request) is dict and request.get("schema") in shadow.VERSIONS
    if counted_review is not None and (
        not single
        or request["schema"] != counted_review
        or type(reply) is not dict
        or reply.get("raw") is None
    ):
        raise ValueError("expected_counted_shadow_review")
    _check_envelope(room, text, proposal, allow_status=single, counted=counted_review is not None)
    names = _targets(room, text)
    check = shadow.opinion if single else _opinion
    opinion = check(text, names, request, reply)
    route = proposal["route"]
    if route != "write":
        return Comparison(route, "no_proposal" if opinion is None else "review_only")
    goals = _goals(room, text, proposal, names, registered_rooms)
    ops = {step["op"] for step in goals.values()}
    if "bright" in ops:
        shape = "level_keep" if "preserve" in ops else "level_power"
    elif "preserve" in ops:
        shape = "power_keep"
    else:
        shape = "opposed_power" if len(ops) == 2 else "parallel_power"
    dark = any(step["op"] == "bright" and not request["lamps"][name][0] for name, step in goals.items())
    if opinion is None:
        return Comparison(route, "review_declined", shape, dark)
    return Comparison(route, "equal" if opinion == goals else "different", shape, dark)
