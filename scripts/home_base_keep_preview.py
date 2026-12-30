"""Offline two-lamp review on pinned receipts. No actuator or fallback path.

The study compares local semantic reviews on a fixed four-lamp fixture.
Only the operator running the experiment supplies completions. No tool, gateway
or cloud clients are invoked here. Even agreement produces a preview only.
"""

from __future__ import annotations

from hashlib import sha256
from time import perf_counter

import home_base_lamp_bridge as bridge
import home_base_preview_wire as wire
import home_base_quantity_preview as quantity
import home_base_turn as turn
from home_base_channel_referee import _input
from home_base_plan_coverage import _read, encoded

from ldm.mentor import keep_semantics, nine_wire, pair_coverage, preview_levels


def _agree(record, room, receipts, names):
    text = record["text"]
    devices = {d.name: d for d in room.devices}
    if {d.name for d in room.devices if d.kind == "lamp"} != set(nine_wire.LAMPS):
        raise ValueError("wrong_fixture")
    key = sha256(encoded(record)).hexdigest()
    binding = turn.binding(room, text)
    proposals = []
    for receipt in receipts:
        plan = receipt["plan"]
        bridge._check_envelope(room, text, plan, allow_status=True)
        proposals.append(_read(receipt, devices, text, key, binding, "intent"))
    if proposals[0] != proposals[1]:
        return None
    action = proposals[0]
    if action.route == "mentor":
        return {"route": "mentor"}
    if (
        action.route != "write"
        or len(action.steps) != 1
        or action.steps[0][1] not in ("on", "off")
        or len(action.preserve) != 1
        or any(r["withdrawn"] for r in receipts)
    ):
        return None
    goals = bridge._goals(room, text, receipts[0]["plan"], set(names), tuple(record["registered_rooms"]))
    return [[n, goals[n]["op"], goals[n]["value"]] for n in names]


def review(record, first, second, complete, *, check_keep):
    """Pass fixed 9B outputs through the preview wire. No releases to the office."""
    start = perf_counter()
    if check_keep not in ("contrast", "original", "none", "endpoint"):
        raise ValueError("invalid_review_mode")
    room, text = _input(record), record["text"]
    if quantity.amounts(room, text) is not None:
        return None
    fixture = nine_wire.synthetic_room("")
    result = wire.reviewed(
        text,
        room,
        lambda _, names: _agree(record, room, (first, second), names),
        complete,
        lambda: fixture,
        method=keep_semantics,
        allow_handoff=True,
    )
    if result is None or not result["计划"]:
        return result
    plan = result["计划"]
    (keep,) = plan["保持原状"]
    (step,) = plan["步骤"]
    if check_keep != "none":
        try:
            if check_keep == "contrast":
                same = keep_semantics.unchanged(text, keep, complete)
            elif check_keep == "endpoint":
                same = keep_semantics.endpoint(text, keep, complete)
            else:
                same = (
                    pair_coverage._category(
                        text,
                        complete,
                        preview_levels.PRESERVE + f"\n现在只问「{keep}」。",
                        ["保持", "另有要求", "不明"],
                    )
                    == "保持"
                )
            if not same:
                result.update(计划=None, 结果="uncertain_keep")
        except (TypeError, ValueError, OSError, KeyError, RuntimeError):
            result.update(计划=None, 结果="local_review_failed")
    states = {d["display_name"]: d["state"]["power"] for d in fixture["devices"]}
    name, power = step["设备"], step["动作"] == "on"
    if result["计划"] and states[name] is power:
        result.update(计划=None, 结果="verified_unchanged", 已核实灯态=(name, power, keep))
    result["总耗时毫秒"] = round((perf_counter() - start) * 1000)
    return result
