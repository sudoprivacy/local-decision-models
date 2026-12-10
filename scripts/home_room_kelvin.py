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


def select_room_kelvin(text, target, device, choose):
    mentions = kelvin_mentions(text)
    if not mentions:
        return None, 0
    if len(mentions) > 4:
        return {"target": target, "action": "clarify"}, 0
    before = device.get("color_temperature_kelvin")
    state, question, modes = kelvin_mode_question(text, device.get("网关名称") or target)
    mode, elapsed = choose(state, question, modes)
    if mode == "other":
        return {"target": target, "action": "other"}, elapsed
    result = {"target": target, "action": "clarify"}
    if mode not in ("set", "lower", "raise"):
        return result, elapsed
    index = 0
    if len(mentions) > 1:
        options = {i: f"最终调到「{span}」" for i, (span, _) in enumerate(mentions)}
        options[None] = "没有指定唯一终点"
        index, cost = choose(state, "原话里哪一项才是所需的最终读数？", options)
        elapsed += cost
        if type(index) is not int or index not in options:
            return result, elapsed
    goal = mentions[index][1]
    if goal is None or type(before) is not int or not 2700 <= before <= 6500:
        return result, elapsed
    if device.get("在线") is not True or device.get("power") is not True:
        return result, elapsed
    if (mode == "lower" and goal > before) or (mode == "raise" and goal < before):
        return result, elapsed
    action = "keep" if goal == before else "warmer" if goal < before else "cooler"
    result.update(action=action, room_kelvin={"before": before, "goal": goal, "literal": mentions[index][0]})
    return result, elapsed
