"""Render exact, already-grounded lamp values for an isolated model coverage comparison."""

from home_lamp_coverage import device_scope_spec, single_specs
from home_single_power_review import target_name


def describe_goal(row, plan):
    if (row["label"] != plan["target"] or row["product_type"] != 3 or row["online"] is not True
            or plan.get("executed") is not False or plan.get("mode") != "advice"):
        raise ValueError("Expected advice on one online lamp")
    keys = set(plan) & {"room_brightness", "room_kelvin"}
    if len(keys) != 1:
        raise ValueError("Expected one numeric goal")
    field, = keys
    prop = plan[field]
    brightness = field == "room_brightness"
    key = "brightness_percent" if brightness else "color_temperature_kelvin"
    before, goal = prop["before"], prop["goal"]
    low, high = (1, 100) if brightness else (2700, 6500)
    if (not all(type(v) is int and low <= v <= high for v in (before, goal))
            or row["state"].get(key) != before or before == goal):
        raise ValueError("Expected a changed value grounded in the current observation")
    higher, lower = ("brighten", "dim") if brightness else ("cooler", "warmer")
    if plan["action"] != (higher if goal > before else lower):
        raise ValueError("Inconsistent goal direction")
    on = plan.get("same_lamp_open", False)
    power = row["state"].get("power")
    if type(on) is not bool or type(power) is not bool or (not power and not on):
        raise ValueError("Lamp power is unknown or insufficient")
    if not power and plan.get("room_power_confirmation") != {
        "target": row["label"], "before": False, "action": "turn_on"
    }:
        raise ValueError("Expected matching power-on step")
    if power and "room_power_confirmation" in plan:
        raise ValueError("Unexpected power-on step")
    if brightness:
        mode, amount = prop["mode"], prop["amount"]
        if type(amount) is not int or not 1 <= amount <= 100:
            raise ValueError("Invalid brightness quantity")
        if mode == "set":
            expected, verb = amount, f"将亮度设为{goal}%"
        elif mode in ("up_default", "up_by", "down_default", "down_by"):
            up = mode in ("up_default", "up_by")
            expected = min(100, before + amount) if up else max(1, before - amount)
            change = "提高" if up else "降低"
            basis = "按约定的一小步" if mode.endswith("_default") else ""
            verb = f"{basis}将亮度{change}{amount}个百分点，目标为{goal}%"
        else:
            raise ValueError("Unknown brightness adjustment")
        if expected != goal:
            raise ValueError("Brightness quantity disagrees with goal")
        prior = f"亮度{before}%"
    else:
        prior, verb = f"色温{before}K", f"将色温设为{goal}K"
    return ("已开，" if power else "已关，") + prior, ("打开电源并" if on else "") + verb


def goal_specs(text, row, plan):
    prior, effect = describe_goal(row, plan)
    name = target_name(row)
    old = single_specs(text, row.get("display_name", row["label"]), plan["action"],
                       also_on=plan.get("same_lamp_open", False))
    state = {"员工原话": text, "这次只处理": name, "当前状态": prior, "准备执行": effect}
    return (
        device_scope_spec(text),
        old[1],
        (state, old[1][1], old[1][2]),
        (state, "只按这个方案操作以后，用户要求调整的所有对象和属性是否都已处理？",
         {"exact": "已满足本次请求，其他设备和属性维持原状即可",
          "other": "仍需进行别的操作，或这个方案不符合原话，或没有要求现在执行"}),
        ({"员工原话": text, "本次方案": {name: effect}, "其他灯和窗帘": "全部保持不变"},
         "比较每一项。现在执行这一份清单能否完整满足原话？",
         {"other": "不能，有遗漏、数值或对象错误、或不是当前要求", "exact": "能，已完整覆盖所有要求"}),
    )


def _compare(specs, option_votes, expected):
    # Keep the exact deployment kernel for batches of up to four. No decision is dispatched.
    elapsed = 0
    result = []
    for start in range(0, len(specs), 4):
        part = specs[start:start + 4]
        answers, cost = option_votes(part, "default")
        votes = list(answers)
        if len(votes) != len(part) or any(v not in spec[2] for v, spec in zip(votes, part)):
            raise ValueError("Incomplete coverage assessment")
        result.extend(votes)
        elapsed += cost
    return [x == y for x, y in zip(result, expected, strict=True)], elapsed


def measure(text, row, plan, option_votes):
    specs = goal_specs(text, row, plan)
    return _compare(specs, option_votes, ["exact"] * len(specs))


def power_specs(text, row, action):
    from home_room_selection import lamp_direction_question
    from home_single_power_review import single_power_specs

    if action not in ("turn_on", "turn_off"):
        raise ValueError("Expected a power change")
    name = target_name(row)
    verb = "打开" if action == "turn_on" else "关闭"
    old = single_specs(text, name, action)
    named = single_power_specs(text, name)
    state = {"员工原话": text, "本次立即操作": {name: verb + "电源"}, "其他设备和属性": "保持不变"}
    agreement = (state, "这一项操作能否完整满足原话中希望现在执行的全部要求？",
                 {"exact": "能，原话只委托开关这一盏灯，方案完全正确",
                  "other": "不能，仍需做其他操作、目标或方向不符，或未要求现在动手"})
    kind = ({"员工原话": text}, "这次委托要执行的全部操作属于哪一种？",
            {"exact": "只开或者只关一盏灯，无需动别的设备，也不用调亮度或色温",
             "more": "需要多盏灯、其他设备或亮度色温等额外操作",
             "other": "没有要求马上开关一盏灯"})
    return (lamp_direction_question(text), named[0], named[1], named[2], old[1], agreement, kind)


def classify_one(text, row, action, option_votes):
    specs = power_specs(text, row, action)
    return _compare(specs, option_votes, [action, action] + ["exact"] * (len(specs) - 2))
