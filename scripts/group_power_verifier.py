"""Independent full-room lamp-power advice for an isolated joint decision scorer."""
from time import perf_counter

from joint_lamp_decision import ballot, decision, model_request


def group_inventory(observation):
    if set(observation) != {"observed_at", "lamps"} or not isinstance(observation["observed_at"], str):
        raise ValueError("Expected a timestamped lamp inventory")
    lamps = observation["lamps"]
    if not isinstance(lamps, list) or not 2 <= len(lamps) <= 13:
        raise ValueError("Unsupported lamp inventory")
    if any(not isinstance(row, dict) or set(row) != {"label", "name"} for row in lamps):
        raise ValueError("Expected only the identity of each lamp")
    labels = [row["label"] for row in lamps]
    names = [row["name"] for row in lamps]
    for values in [labels, names]:
        if any(not isinstance(v, str) or not v.strip() for v in values) or len(set(values)) != len(values):
            raise ValueError("Missing or ambiguous lamp identity")
    return labels, names


def score_group_power(observation, text, infer):
    """Pass both orders to the joint inference backend and expose only their common result."""
    labels, names = group_inventory(observation)
    orders = [names, names[::-1]]
    start = perf_counter()
    responses = infer([model_request(ballot(text, order)) for order in orders])
    forward, reverse = [decision(reply, order)[2] for reply, order in zip(responses, orders, strict=True)]
    elapsed = round((perf_counter() - start) * 1000)
    return group_power_advice(observation["observed_at"], labels, forward, reverse, elapsed)


def group_power_advice(observed_at, labels, forward, reverse, elapsed_ms):
    """Format two scored plans, each expressed in its own device order."""
    states = {"+": "on", "-": "off", ".": "keep"}
    for plan in (forward, reverse):
        if plan is not None and (not isinstance(plan, str) or len(plan) != len(labels) or set(plan) - states.keys()):
            raise ValueError("Plan does not match the registered lamp list")
    agreed = forward is not None and reverse is not None and forward == reverse[::-1] and set(forward) != {"."}
    goals = {label: states[s] for label, s in zip(labels, forward, strict=True)} if agreed else {}
    return {"schema": "residential.room.group_power_plan.v1", "mode": "advice", "model": "home-decision-9b",
            "executed": False, "observed_at": observed_at, "inference_ms": elapsed_ms,
            "scope": "immediate" if agreed else "unverified", "goals": goals}
