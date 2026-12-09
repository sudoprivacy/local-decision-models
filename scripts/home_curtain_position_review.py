"""Read-only comparison of explicit curtain positions using the residential scorer."""

from fractions import Fraction


def _positions(values):
    positions = tuple(values)
    if (not positions or any(type(p) is not int or not 0 <= p <= 100 for p in positions)
            or len(set(positions)) != len(positions)):
        raise ValueError("expected distinct whole percentages from 0 to 100")
    return positions


def choose_curtain_position(choose, text, observation, positions, *, reverse=False):
    positions = _positions(positions)
    state = {
        "user_request": text,
        "device": {"kind": "窗帘", **observation},
        "allowed_positions": list(positions),
        "rules": [
            "只在用户现在明确要求移动这幅窗帘到一个已登记的绝对位置时选择该位置。",
            "超出登记范围时不能就近替换。询问、否定、举例、未来规则、相对位移或对象不明确时都不移动。",
            "窗帘不在线、未校准、正在移动或已经在所要求的位置时保持现状。",
        ],
    }
    candidates = [(p, f"现在将窗帘移动到绝对位置 {p}%") for p in positions]
    candidates.append((None, "本次不移动窗帘"))
    if reverse:
        candidates.reverse()
    return choose(
        state,
        {"question": "此次是否应当移动窗帘？若应当移动，请选用户指定的最终位置。",
         "options": [description for _, description in candidates]},
        [position for position, _ in candidates],
        require_full_input=True,
    )


def review_curtain_request(choose, text, observation, positions, *, reverse=False):
    """Score the speech act first, then the requested value. Return advice only."""
    positions = _positions(positions)

    def question(state, prompt, alternatives):
        if reverse:
            alternatives = list(reversed(alternatives))
        return choose(state, {"question": prompt, "options": [s for _, s in alternatives]},
                      [key for key, _ in alternatives], require_full_input=True)

    state = {
        "user_request": text,
        "device": {"kind": "窗帘", **observation},
        "allowed_positions": list(positions),
    }
    intent, elapsed = question(state, "原话对窗帘提出的是哪一种需求？", [
        ("move", "现在把这幅窗帘移动到明确的绝对位置"),
        ("read", "询问状态、方法、可行性或原因"),
        ("future", "设定未来的安排或触发条件"),
        ("hold", "否定、保持、取消、引用示例，或只操作其他设备"),
        ("clarify", "只给了相对位移、没有确定位置，或需要澄清"),
    ])
    if intent != "move":
        return None, elapsed
    value, value_ms = question(state, "用户明确要求的最终绝对开度是哪一个？原话没指定这些值时选择表示没有匹配终点的选项。", [
        *[(p, f"目标开度是 {p}%") for p in positions],
        (None, "原话另有数值、相对变化或没有唯一明确终点"),
    ])
    if (not observation["online"] or not observation["calibrated"]
            or observation["position"] != observation["target"] or value == observation["position"]):
        value = None
    return value, elapsed + value_ms


def _chinese_number(value):
    digits = "零一二三四五六七八九"
    if value < 10:
        return digits[value]
    if value == 100:
        return "一百"
    tens, units = divmod(value, 10)
    return (digits[tens] if tens > 1 else "") + "十" + (digits[units] if units else "")


def position_label(percent):
    """Describe a registered absolute opening without assuming the motor direction."""
    labels = [f"{percent}%", "百分之" + _chinese_number(percent)]
    tens, units = divmod(percent, 10)
    if units == 0:
        labels.append(_chinese_number(tens) + "成")
    elif units == 5:
        labels.append(_chinese_number(tens) + "成半" if tens else "半成")
    fraction = Fraction(percent, 100)
    if 1 < fraction.denominator <= 20:
        labels.append(_chinese_number(fraction.denominator) + "分之" + _chinese_number(fraction.numerator))
    if percent == 50:
        labels.append("一半")
    return "、".join(labels)


def review_curtain_alternatives(choose, text, observation, positions, *, reverse=False):
    """Compare movement with speech-only and deferred requests in one scoring call."""
    positions = _positions(positions)
    state = {"user_request": text, "device": {"kind": "窗帘", **observation},
             "allowed_positions": list(positions)}
    options = [(value, f"现在让窗帘实际停在这个绝对开度：{position_label(value)}") for value in positions]
    options.extend([
        ("explain", "只用语言回答：查读数、说明方法、复述、翻译或演示如何表达。"),
        ("defer", "此时保持：用户否定、取消、在作假设或约定将来的动作。"),
        ("unspecified", "没有可执行的绝对终点：相对位移、未登记的值、别的设备或请求不明。"),
    ])
    if reverse:
        options.reverse()
    prompt = {"question": "屋主这整句话希望系统现在做什么？区分被提到的动作和实际交办的动作。",
              "options": [label for _, label in options]}
    value, elapsed = choose(state, prompt, [key for key, _ in options], require_full_input=True)
    if (type(value) is not int or value not in positions or not observation["online"]
            or not observation["calibrated"] or observation["position"] != observation["target"]
            or value == observation["position"]):
        return None, elapsed
    return value, elapsed


def review_curtain_consensus(choose, text, observation, positions):
    """Propose a position only when the same scorer agrees after reversing the choices."""
    positions = _positions(positions)
    first, elapsed = review_curtain_alternatives(choose, text, observation, positions)
    if first is None:
        return None, elapsed
    second, repeated_ms = review_curtain_alternatives(choose, text, observation, positions, reverse=True)
    return (first if first == second else None), elapsed + repeated_ms
