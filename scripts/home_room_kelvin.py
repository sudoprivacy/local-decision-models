"""Ground an absolute lamp color temperature in the employee's words and current reading."""

import re
from decimal import Decimal

# One-to-one character folding preserves the span in the original message.
_FOLD = str.maketrans("０１２３４５６７８９，．＋－−ＫｋK", "0123456789,.+--KkK")
_AMOUNT = re.compile(
    r"(?<![0-9a-zA-Z.,+负\-])(?P<number>[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    r"(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)\s*(?:[Kk](?![A-Za-z0-9])|开尔文)"
)


def kelvin_mentions(text):
    mentions = []
    for match in _AMOUNT.finditer(text.translate(_FOLD)):
        number = match["number"].replace(",", "")
        # Keep invalid amounts visible as possible referents without expanding exponents.
        value = Decimal(number) if len(number) <= 15 and "e" not in number.lower() else None
        valid = value is not None and 2700 <= value <= 6500 and value == value.to_integral_value()
        mentions.append((text[match.start():match.end()], int(value) if valid else None))
    return mentions


def amount_question(raw, literal, before):
    return ({"员工原话": raw, "原文里的数值": literal, "该灯原来色温K": before},
            "员工说出的数值是什么意思？只在明确说调到该数值时选最终读数。", {
                "endpoint": "调完后正好是这个绝对色温",
                "difference": "比当前再增加或减少这个数",
                "other": "没有唯一的新目标，数值是背景或尚不执行",
            })


def kelvin_mode_question(text, name):
    state = {"员工原话": text, "灯": name}
    modes = {
        "lower": "降到或降至某个终点，明确要往低处调",
        "raise": "升到或升至某个终点，明确要往高处调",
        "set": "直接设定最终温度，没有要求升高或降低",
        "delta": "增加或减少这么多度，数字表示变化量",
        "other": "数字只是背景，这次要做别的设备操作",
        "passive": "不操作、多个终点未定或无法明确",
    }
    return state, "只按原句的用词，员工给的数字表示哪种操作？", modes


def kelvin_meaning_question(text, name):
    state = {"员工原话": text, "灯": name, "数量释义": {
        "终点": "调到某个数值，完成后仪表就显示这个数。调低到或升高到分别保留方向。",
        "差额": "调高或调低若干度，数值是本次加减量。必须先知道原有读数才能算出结果。",
    }}
    return state, "只读员工原文，这个要求中的数值与最终读数是什么关系？", {
        "delta": "要在原读数上加或减这个数。数值是差额，终点还要算。",
        "lower": "最终等于给定数，且原文指定往低调。",
        "raise": "最终等于给定数，且原文指定往高调。",
        "set": "最终等于给定数，升降方向由原有读数决定。",
        "other": "温度是背景；原文真正要操作的是另一项。",
        "passive": "没有当前要执行的唯一目标。",
    }


def select_room_kelvin(text, target, device, choose, *, choose_pair=None):
    mentions = kelvin_mentions(text)
    if not mentions:
        return None, 0
    if len(mentions) > 4:
        return {"target": target, "action": "clarify"}, 0
    before = device.get("color_temperature_kelvin")
    name = device.get("网关名称") or target
    first = kelvin_mode_question(text, name)
    second = kelvin_meaning_question(text, name)
    if choose_pair is None:
        mode, elapsed = choose(*first)
    else:
        votes, elapsed = choose_pair(first, second)
        mode = next(votes)
    if mode == "other":
        return {"target": target, "action": "other"}, elapsed
    result = {"target": target, "action": "clarify"}
    if mode not in ("set", "lower", "raise"):
        return result, elapsed
    if choose_pair is None:
        meaning, cost = choose(*second)
        elapsed += cost
    else:
        meaning = next(votes)
    if meaning not in ("set", "lower", "raise") or {mode, meaning} == {"lower", "raise"}:
        return result, elapsed
    index = 0
    if len(mentions) > 1:
        options = {i: f"最终调到「{span}」" for i, (span, _) in enumerate(mentions)}
        options[None] = "没有指定唯一终点"
        index, cost = choose(first[0], "原话里哪一项才是所需的最终读数？", options)
        elapsed += cost
        if type(index) is not int or index not in options:
            return result, elapsed
    goal = mentions[index][1]
    if goal is None or type(before) is not int or not 2700 <= before <= 6500:
        return result, elapsed
    if device.get("在线") is not True or device.get("power") is not True:
        return result, elapsed
    if ("lower" in (mode, meaning) and goal > before) or ("raise" in (mode, meaning) and goal < before):
        return result, elapsed
    action = "keep" if goal == before else "warmer" if goal < before else "cooler"
    result.update(action=action, room_kelvin={"before": before, "goal": goal, "literal": mentions[index][0]})
    return result, elapsed


COMPOUND_SCOPES = {
    "both": "现在打开同一盏灯，色温直接设定到给出的终点；原话没有要求往高或往低",
    "both_up": "现在开同一盏灯，并明确要求往高调到给定的最终色温",
    "both_down": "现在开同一盏灯，并明确要求往低调到给定的最终色温",
    "scalar": "现在只设一盏灯的最终色温，保持电源原样",
    "power": "现在只改变灯的电源，温度只是说明或原有设置",
    "delta": "温度数字是增减量，不能当作设定后的读数",
    "mixed": "设备不是同一盏、要操作多盏灯，或最终目标尚未确定",
    "passive": "查状态、问用法、转述、撤销、以后执行或暂缓操作",
}


def scope_question(raw, lamps):
    return ({"员工原话": raw, "本次房间灯具": list(lamps)},
            "看完整句，员工对电源和色温分别要求怎么处理？", COMPOUND_SCOPES)


def compound_choice(text, devices, choose, paired=None, *, choose_scope=None):
    """Return a proposal for two explicit actions on the same lamp, or no proposal."""
    mentions = kelvin_mentions(text)
    if not mentions or len(mentions) > 4:
        return None, 0
    lamps = [row for row in devices if row["product_type"] == 3]
    if not lamps:
        return None, 0
    names = {row["label"]: row.get("display_name") or row["label"] for row in lamps}
    context = {"员工原话": text, "房间灯具": list(names.values())}
    role, elapsed = (choose_scope or choose)(*scope_question(text, list(names.values())))
    if role in ("scalar", "power"):
        return None, elapsed
    if role not in ("both", "both_up", "both_down"):
        return {"target": None, "action": "clarify"}, elapsed
    options = {**names, None: "没有一盏灯同时符合这两项要求"}
    target, cost = choose(context, "员工现在既要开电源又要设色温的是哪一盏灯？", options)
    elapsed += cost
    if target not in names:
        return {"target": None, "action": "clarify"}, elapsed
    values = {i: f"最终色温为「{literal}」" for i, (literal, _) in enumerate(mentions)}
    if len(values) == 1:
        literal, goal = mentions[0]
    else:
        i, cost = choose(context, "原话明确指定的最终数值是哪项？", {**values, None: "没有唯一终点"})
        elapsed += cost
        if type(i) is not int or i not in values:
            return {"target": None, "action": "clarify"}, elapsed
        literal, goal = mentions[i]
    if goal is None:
        return {"target": None, "action": "clarify"}, elapsed
    row = next(row for row in lamps if row["label"] == target)
    before = row["state"].get("color_temperature_kelvin")
    if row.get("online") is not True or type(row["state"].get("power")) is not bool or type(before) is not int or not 2700 <= before <= 6500:
        return {"target": None, "action": "clarify"}, elapsed
    if (role == "both_up" and goal < before) or (role == "both_down" and goal > before):
        return {"target": None, "action": "clarify"}, elapsed
    proposal = {**context, "待执行的两个动作": [f"现在打开{names[target]}", f"把同一盏{names[target]}的色温设到{goal}K"]}
    verdicts = {True: "原话要求现在执行这两步，灯和目标色温全部准确",
                False: "任一步是多余的、对象或色温不对，或者现在不应执行"}
    first = (proposal, "执行这两步是否完整符合本次原话？", verdicts)
    second = (proposal, first[1], dict(reversed(list(verdicts.items()))))
    if paired is not None:
        votes, cost = paired(first, second)
        votes = list(votes)
    else:
        a, ca = choose(*first)
        b, cb = choose(*second)
        votes, cost = [a, b], ca + cb
    elapsed += cost
    if votes != [True, True]:
        return {"target": None, "action": "clarify"}, elapsed
    action = "warmer" if goal < before else "cooler" if goal > before else "keep"
    return {"target": target, "action": action, "room_kelvin": {"goal": goal, "before": before, "literal": literal},
            "same_lamp_open": True}, elapsed
