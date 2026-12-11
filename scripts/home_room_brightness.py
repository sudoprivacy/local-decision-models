"""Ground a model-selected lamp brightness action in its fresh reading and the employee's quantity."""

MODES = {
    "up_default": "在当前亮度上提高家庭约定的一小步，未指定变化量",
    "down_default": "在当前亮度上降低家庭约定的一小步，未指定变化量",
    "up_by": "这次按员工说的明确数值增加这么多百分点",
    "down_by": "这次按员工说的明确数值减少这么多百分点",
    "set": "将最终亮度设成话语指定的那个百分比",
    "none": "本轮没有要求立刻改变这盏灯的亮度",
}


def validate_brightness_request(request, text):
    if (not isinstance(request, dict) or request.keys() != {"step_pp", "amounts"}
            or type(request["step_pp"]) is not int or not 1 <= request["step_pp"] <= 100
            or not isinstance(request["amounts"], list) or len(request["amounts"]) > len(text)):
        raise ValueError("invalid room brightness context")
    offset = 0
    for mention in request["amounts"]:
        if (not isinstance(mention, dict) or mention.keys() != {"literal", "value"}
                or not isinstance(mention["literal"], str) or not mention["literal"]
                or (mention["value"] is not None and
                    (type(mention["value"]) is not int or not 1 <= mention["value"] <= 100))):
            raise ValueError("invalid room brightness quantity")
        index = text.find(mention["literal"], offset)
        if index < 0:
            raise ValueError("room brightness quantity missing from employee text")
        offset = index + len(mention["literal"])
    return request


def ground_brightness(plan, text, room, request, choose):
    action = plan["action"]
    if action not in ("brighten", "dim", "keep") or any(k in plan for k in ("room_kelvin", "room_backlight", "room_contact")):
        return plan
    row = next((r for r in room["devices"] if r["label"] == plan["target"] and r["product_type"] == 3), None)
    if row is None:
        return plan
    state = row["state"]
    before = state.get("brightness_percent")
    if row["online"] is not True or state.get("power") is not True or type(before) is not int or not 1 <= before <= 100:
        return plan
    step = request["step_pp"]
    inputs = {"员工原话": text, "选中灯具": row.get("display_name") or row["label"],
              "网关当前亮度百分比": before, "家庭默认每小步百分点": step}
    elapsed = plan["inference_ms"]
    mode, cost = choose(inputs, "员工是要把最终亮度设到某个值、改变多少、还是只改变默认的一步？", MODES)
    elapsed += cost
    plan = {**plan, "inference_ms": elapsed}
    if mode == "none":
        return plan if action == "keep" else {**plan, "action": "clarify"}
    mentions = request["amounts"]
    rejected = {**plan, "action": "clarify"}
    if len(mentions) > 4 or any(m["value"] is None for m in mentions):
        return rejected
    literal = None
    if mode in ("up_default", "down_default"):
        if mentions:
            return rejected
        amount = step
    elif mode in ("up_by", "down_by", "set") and mentions:
        values = {m["value"]: m["literal"] for m in mentions}
        amount = next(iter(values))
        if len(values) > 1:
            options = {n: f"{n} 是本次所指的目标或变化量" for n in values}
            options[None] = "缺少唯一数值"
            amount, cost = choose(inputs, "忽略原有状态和被明确排除的数字，哪一个数是本次操作实际采用的量？", options)
            elapsed += cost
            if type(amount) is not int or amount not in values:
                return {**rejected, "inference_ms": elapsed}
        literal = values[amount]
    else:
        return rejected
    goal = (amount if mode == "set" else min(100, before + amount) if mode in ("up_default", "up_by")
            else max(1, before - amount))
    direction = "brighten" if goal > before else "dim" if goal < before else "keep"
    at_limit = goal == before and ((before == 100 and action == "brighten" and mode in ("up_default", "up_by"))
                                   or (before == 1 and action == "dim" and mode in ("down_default", "down_by")))
    if direction != action and not at_limit:
        return {**rejected, "inference_ms": elapsed}
    return {**plan, "action": direction, "inference_ms": elapsed,
            "room_brightness": {"before": before, "goal": goal, "mode": mode, "amount": amount, "literal": literal}}
