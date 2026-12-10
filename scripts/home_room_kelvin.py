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
