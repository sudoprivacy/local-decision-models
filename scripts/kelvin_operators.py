"""Ground the role of each Kelvin quantity using the employee's whole request."""

from decimal import Decimal

from home_room_kelvin import _AMOUNT, _FOLD, _HAN_DIGITS, _HAN_PLACES

OPERATORS = {
    "set": "设定一个最终色温，员工未限制只能升或只能降。",
    "lower_to": "降低到这个最终色温，只允许向低处调。",
    "raise_to": "升高到这个最终色温，只允许向高处调。",
    "subtract": "从当前色温减去这么多 K，数值是减量。",
    "add": "在当前色温加上这么多 K，数值是增量。",
    "context": "此数只说原来的读数、背景或被更正的旧值。",
    "defer": "整句未要求立即调节这盏灯的色温，或不能明确完整办理。",
}


def chinese_value(words):
    """Recognize explicitly written places; omitted-place shorthand is ambiguous."""
    words = words.replace("两千", "二千").replace("两百", "二百")
    below_thousand = "千" not in words
    if below_thousand:
        if words.startswith("十"):
            words = "一" + words
        # Use the same place and zero grammar for the tail of a four-digit value.
        words = "四千" + ("" if "百" in words else "零") + words
    parts = _HAN_PLACES.fullmatch(words)
    if not parts:
        return None
    thousands, hundreds, zero, tens, ones = parts.groups()
    gap = (not hundreds and (tens or ones)) or (hundreds and not tens and ones)
    if bool(zero) != bool(gap):
        return None
    digits = "零" + _HAN_DIGITS
    value = sum(digits.index(digit) * weight for digit, weight
                in zip((thousands, hundreds, tens, ones), (1000, 100, 10, 1)) if digit)
    return value - 4000 if below_thousand else value


def amounts(text):
    result = []
    for match in _AMOUNT.finditer(text.translate(_FOLD)):
        if match["words"]:
            value = chinese_value(match["words"])
        else:
            token = match["number"].replace(",", "")
            number = Decimal(token) if len(token) <= 15 and "e" not in token.lower() else None
            value = int(number) if number is not None and number == number.to_integral_value() else None
        literal = text[match.start():match.end()]
        result.append((literal, value if value is not None and 1 <= value <= 6500 else None))
    return result


def questions(text, name, mentions):
    specs = []
    for index, (literal, value) in enumerate(mentions):
        state = {"员工原话": text, "所选灯具": name, "原话中的数值": [
            {"原文": span, "数值K": n} for span, n in mentions],
                 "本题数值": {"序号": index + 1, "原文": literal, "数值K": value}}
        specs.append((state, "读完整句，这个数值在现在要求执行的色温操作中起什么作用？", OPERATORS))
    return specs


def resolve(mentions, votes, before, *, online, power):
    if len(mentions) != len(votes) or not 1 <= len(mentions) <= 4 or any(v not in OPERATORS for v in votes):
        return None
    active = [(span, amount, vote) for (span, amount), vote in zip(mentions, votes) if vote != "context"]
    if len(active) != 1 or active[0][2] == "defer" or online is not True or power is not True:
        return None
    literal, amount, operator = active[0]
    if type(amount) is not int or not 1 <= amount <= 6500 or type(before) is not int or not 2700 <= before <= 6500:
        return None
    if operator in ("add", "subtract"):
        references = [value for (_, value), role in zip(mentions, votes) if role == "context"]
        if any(value != before for value in references):
            return None
    goal = amount
    if operator == "add":
        goal = before + amount
    elif operator == "subtract":
        goal = before - amount
    if not 2700 <= goal <= 6500 or (operator == "lower_to" and goal > before) or (operator == "raise_to" and goal < before):
        return None
    action = "keep" if goal == before else "warmer" if goal < before else "cooler"
    data = {"before": before, "goal": goal, "literal": literal}
    if operator in ("subtract", "add"):
        data.update(operator=operator, amount=amount)
    return {"action": action, "room_kelvin": data}


def operator_votes(scorer, role, text, name, mentions):
    specs = questions(text, name, mentions)
    reversed_specs = [(state, question, dict(reversed(tuple(options.items()))))
                      for state, question, options in specs]
    votes, elapsed = scorer.option_votes(specs + reversed_specs, role)
    from provider import TiedDecision
    try:
        ordered = list(votes)
    except TiedDecision:
        return [], elapsed
    size = len(mentions)
    if ordered[:size] != ordered[size:]:
        return [], elapsed
    return ordered[:size], elapsed


def select_kelvin(scorer, role, text, target, device, choose=None, *, choose_pair=None):
    mentions = amounts(text)
    if not mentions:
        return None, 0
    result = {"target": target, "action": "clarify"}
    if len(mentions) > 4:
        return result, 0
    votes, elapsed = operator_votes(scorer, role, text, device.get("网关名称") or target, mentions)
    selected = resolve(mentions, votes, device.get("color_temperature_kelvin"),
                       online=device.get("在线"), power=device.get("power"))
    if selected is not None:
        result.update(selected)
    return result, elapsed
