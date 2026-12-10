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


def select_adjustment_aware_action(text, room, completed, latest, choose):
    """Rank the room action and verify the requested response on the same checkpoint."""
    plan = resolve_catalog_reference(text, room, completed, latest, choose)
    plan = proposed_power_matches(plan, text, choose, verify_order=True)
    return check_adjustment_request(plan, text, choose)
