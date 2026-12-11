"""Verify whether a proposed room adjustment should happen in the current turn."""

from home_power_reference import requested_response_question, resolve_catalog_reference
from home_power_speech import proposed_power_matches

ADJUSTMENTS = frozenset({
    "brighten", "dim", "warmer", "cooler", "position", "open", "close",
    "open_contact", "close_contact", "backlight_on", "backlight_off",
})


def check_adjustment_request(plan, text, choose, *, verify_order=False):
    if plan["action"] not in ADJUSTMENTS:
        return plan
    state, question, choices = requested_response_question(text)
    response, cost = choose(state, question, choices)
    if verify_order and response == "act":
        response, extra = choose(state, question, dict(reversed(list(choices.items()))))
        cost += extra
    elapsed = plan["inference_ms"] + cost
    if response == "act":
        return {**plan, "inference_ms": elapsed}
    if response == "explain":
        return {"target": plan["target"], "action": "explain", "about_action": plan["action"], "inference_ms": elapsed}
    if response == "hold":
        return {"target": plan["target"], "action": "hold", "inference_ms": elapsed}
    return {"target": None, "action": "clarify", "inference_ms": elapsed}


def select_adjustment_aware_action(text, room, completed, latest, choose, *, choose_pair=None):
    """Rank the room action and verify the requested response on the same checkpoint."""
    plan = resolve_catalog_reference(text, room, completed, latest, choose)
    plan = proposed_power_matches(plan, text, choose, verify_order=True)
    return ground_curtain_position(check_adjustment_request(plan, text, choose), text, room, choose,
                                 choose_pair=choose_pair)


def ground_curtain_position(plan, text, room, choose, *, choose_pair=None):
    if plan["action"] not in ("open", "close", "position"):
        return plan

    from home_room_curtain_position import confirm_curtain_move, curtain_quantities, extract_curtain_request

    if plan["action"] != "position" and not curtain_quantities(text):
        return plan

    row = next((d for d in room["devices"] if d["label"] == plan["target"]), None)
    if row is None or row["product_type"] != 6:
        return {**plan, "action": "clarify"}
    state = row["state"]
    before = state.get("position_percent")
    if (row.get("online") is not True or state.get("travel_calibrated") is not True
            or type(before) is not int or not 0 <= before <= 100
            or type(state.get("target_position_percent")) is not int or state["target_position_percent"] != before):
        return {**plan, "action": "unavailable"}

    value, cost = extract_curtain_request(choose, text)
    plan = {**plan, "inference_ms": plan["inference_ms"] + cost}
    if value is None or value.denominator != 1 or not 0 <= value <= 100:
        return {**plan, "action": "clarify"}
    if value == before:
        return {**plan, "action": "keep"}
    goal = int(value)
    decision, cost = confirm_curtain_move(text, goal, choose, choose_pair=choose_pair)
    plan = {**plan, "action": decision, "inference_ms": plan["inference_ms"] + cost}
    if decision == "explain":
        return {**plan, "about_action": "position"}
    if decision != "position":
        return plan
    return {**plan, "curtain_position": {"before": before, "goal": goal}}
