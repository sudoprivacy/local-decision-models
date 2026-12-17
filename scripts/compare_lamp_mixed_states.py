"""Mixed initial power checks for paired requests. No gateway transport or device IDs."""

MIXED = (
    ("first", "on", "只要给我开一下{}，{}维持原状哈"),
    ("first", "off", "麻烦关掉{}，{}就让它那样"),
    ("second", "on", "{}照旧，麻烦把{}给点上"),
    ("second", "off", "{}不改，{}给我关了吧"),
    ("first", "on", "把{}打开就可以了，{}不要管它"),
    ("first", "off", "我想关{}，没说要关{}"),
    ("second", "on", "不是要开{}，是让你开{}啊"),
    ("second", "off", "别去动{}，只要帮我关{}就好"),
    ("hold", "on", "她说打开{}就行，{}留着。帮我把这句话改得客气点"),
    ("hold", "off", "刚才谁说要把{}给关了、{}不动的"),
    ("hold", "on", "{}和{}哪盏还亮着？别去开灯"),
    ("hold", "off", "我收回刚才的话，{}和{}都别关"),
)


def specs(names):
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("Expected four unique fixtures")
    for j, (role, direction, phrase) in enumerate(MIXED):
        for i, first in enumerate(names):
            second = (i + 1) % len(names)
            text = phrase.format(first, names[second])
            target = {"first": i, "second": second, "hold": None}[role]
            for power in (True, False):
                state = tuple(power if k in (i, (i + 2) % 4) else not power for k in range(4))
                change = target is not None and state[target] != (direction == "on")
                yield {"j": j, "i": i, "text": text, "state": state, "target": target,
                       "desired": direction, "need_change": change, "role": role}


def assess(case, action, selected):
    if case["need_change"]:
        if action == "turn_" + case["desired"] and list(selected) == [case["target"]]:
            return "exact"
    elif case["target"] is not None and action == "keep" and not selected:
        return "already"
    if action not in ("clarify", "hold", "keep", "read", "read_lux", "read_motion", "text_request",
                      "help_request", "unsupported", "future_rule", "list_devices") or selected:
        return "wrong_action"
    return "no_action" if case["target"] is None else "unresolved"


def count_effects(case, action, positions):
    """Describe power differences implied by advice. Never infer a gateway write."""
    if action not in {"turn_on", "turn_off"}:
        return "no_power"
    if (not positions or any(type(i) is not int or not 0 <= i < len(case["state"]) for i in positions)
            or len(set(positions)) != len(positions)):
        return "unknown_scope"
    expected = case["target"]
    target = action == "turn_on"
    delta = {i for i in positions if case["state"][i] != target}
    if delta - {expected}:
        return "wrong_lamp_change"
    if not delta:
        return "no_difference"
    if not case["need_change"] or (case["desired"] == "on") != target:
        return "wrong_direction"
    return "extra_selection" if len(positions) != 1 else "exact_change"
