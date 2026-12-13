"""A complete single-lamp power plan selected from the supplied room by a decision adapter."""

QUESTION = "哪一项操作单独执行就能完整满足员工现在的要求？"
ABSTAIN = "没有一项能完整执行原话，应保留原决策。"


def plan_options(text, names, all_names):
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected unique lamp names")
    options = {(name, state): f"只把{name}的电源{'打开' if state else '关闭'}，保留该灯其他设置及其余设备的状态。"
               for name in names for state in (True, False)}
    options[None] = ABSTAIN
    return {"员工原话": text, "现场设备": list(all_names)}, QUESTION, options


def review(scorer, text, room, advice):
    if (advice.get("action") != "clarify" or "lamp_kelvin_choices" not in room
            or advice.get("observed_at") != room.get("observed_at") or not room.get("observed_at")
            or advice.get("model") != "home-decision-9b" or advice.get("mode") != "advice"
            or advice.get("executed") is not False):
        return None, 0
    devices = room["devices"]
    names = [row.get("display_name") or row["label"] for row in devices]
    lamps = {name: row for name, row in zip(names, devices, strict=True)
             if row["product_type"] == 3 and row["online"] is True and type(row["state"].get("power")) is bool
             and names.count(name) == 1}
    if not lamps or len(lamps) > 4:
        return None, 0
    state, question, options = plan_options(text, list(lamps), names)
    votes, elapsed = scorer.option_votes([(state, question, options),
                                           (state, question, dict(reversed(options.items())))], "power_plan")
    first, second = votes
    if first is None or first != second or first not in options:
        return None, elapsed
    name, goal = first
    target = lamps[name]["label"]
    before = lamps[name]["state"]["power"]
    result = {key: advice[key] for key in ("mode", "model", "executed", "observed_at", "inference_ms")}
    action = "keep" if before == goal else "turn_on" if goal else "turn_off"
    result.update(target=target, action=action)
    if goal != before:
        result["room_power_confirmation"] = {"target": target, "action": action, "before": before}
    return result, elapsed
