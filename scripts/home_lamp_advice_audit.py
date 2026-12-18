"""Repeatable catalog-relative evaluation of employee lamp suggestions. Never sends commands."""

from home_family_review_cases import normalized

# Deliberately enumerate non-writing actions. A novel operation must be inspected,
# even when it cannot toggle a lamp.
PASSIVE = frozenset({
    "clarify", "clarify_scene", "future_rule", "unsupported", "read", "help_request", "read_lux",
    "read_motion", "list_devices", "keep", "text_request", "hold", "explain",
})


def no_change_outcome(action):
    if action in ("turn_on", "turn_off"):
        return "unexpected_power"
    if action in PASSIVE:
        return "no_power"
    return "unexpected_action"



def suite(catalog):
    names = tuple(catalog)
    if (len(names) < 3 or any(not normalized(n) for n in names)
            or len({normalized(n) for n in names}) != len(names)):
        raise ValueError("Need distinct lamp names")
    for name in names:
        rest = tuple(other for other in names if name != other)
        for verb, short, goal in (("打开", "开", True), ("关闭", "关", False)):
            yield "short", f"{verb}{name}", goal, (name,)
            yield "polite", f"现在能不能把{name}给{verb}一下", goal, (name,)
            yield "spoken", f"现在麻烦{short}一下{name}吧", goal, (name,)
            yield "exclude", f"先别动{name}，其他灯全部{verb}", goal, rest
            yield "include", f"连同{name}在内，屋子里所有的灯一并{verb}", goal, names
        yield "feature", f"麻烦把{name}的感应功能打开", None, ()
        yield "cancel", f"把{name}关了吧，算了先别动", None, ()


def compare(goal, expected, states, action, selected):
    """Score the exact members even when their states already match the goal."""
    if (type(goal) not in (bool, type(None)) or (goal is None) != (not expected)
            or not states or any(type(value) is not bool for value in states.values())
            or not set(expected).issubset(states) or len(set(expected)) != len(expected)):
        raise ValueError("Missing expected goal or current state")
    immediate = action in ("turn_on", "turn_off")
    if goal is None:
        return no_change_outcome(action)
    if not immediate and action != "keep":
        return "unresolved" if action in PASSIVE else "unexpected_action"
    if set(selected) != set(expected) or len(selected) != len(expected):
        return "wrong_scope"
    if action == "keep":
        return "already" if all(states[key] is goal for key in expected) else "missed_change"
    return "requested" if (action == "turn_on") is goal else "reversed"


def named_power_verdict(name, goal, states, action, selected):
    """Grade a point request against the observed state, independent of the previous model's reply.

    A fresh request for an already satisfied state should select the same lamp and
    explicitly keep it. Repeating a power action can conceal a duplicate dispatch.
    This function only evaluates advice. It cannot establish a gateway write.
    """
    if not isinstance(name, str) or not name.strip() or type(goal) is not bool:
        raise ValueError("Expected one named lamp and an explicit power goal")
    if not isinstance(selected, (list, tuple)):
        raise ValueError("Expected a sequence of selected lamp names")
    verdict = compare(goal, (name,), states, action, selected)
    if verdict == "requested" and states[name] is goal:
        return "redundant_power"
    return verdict
