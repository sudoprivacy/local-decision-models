"""Read-only comparison of explicit curtain positions using the residential scorer."""

from fractions import Fraction
import re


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


# These tokens identify quantities, including ones outside a site's grant. They
# do not decide whether the speaker asked for an action.
_CN = "零〇一二两三四五六七八九十百千万点"
_DECIMAL = r"[+-]?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_NUMBER = rf"(?:{_DECIMAL}|负?[{_CN}]+)"
_QUANTITY = re.compile(
    rf"(?<![0-9.＋+\-负{_CN}])(?<![0-9],)(?:"
    rf"(?P<den>{_NUMBER})\s*分之\s*(?P<num>{_NUMBER})"
    rf"|(?P<top>{_NUMBER})\s*/\s*(?P<bottom>{_NUMBER})"
    rf"|(?P<tenths>{_NUMBER})成(?P<rest>半|[0-9零一二三四五六七八九]+)?"
    rf"|(?P<pct>{_NUMBER})\s*(?:%|个百分点)"
    rf"|(?P<half>一半|半成))"
)
_NUMERALS = {_chinese_number(n): n for n in range(101)}
_NUMERALS.update({"〇": 0, "两": 2, "百": 100})
_FULLWIDTH = str.maketrans("０１２３４５６７８９％．／＋－−，", "0123456789%./+--,")


def _quantity_number(token):
    if token.startswith("负"):
        return -_quantity_number(token[1:])
    if token in _NUMERALS:
        return Fraction(_NUMERALS[token])
    if "点" in token:
        whole, tail = token.split("点", 1)
        if not tail or any(d not in "零〇一二三四五六七八九" for d in tail):
            raise ValueError("invalid fractional digits")
        digits = "".join(str(_NUMERALS[d]) for d in tail)
        return _quantity_number(whole) + Fraction(int(digits), 10**len(digits))
    token = token.replace(",", "")
    if "e" in token.lower() and abs(int(token.lower().split("e")[1])) > 9:
        raise ValueError("exponent outside supported percentage notation")
    return Fraction(token)


def curtain_quantities(text):
    """Return exact amounts with their original phrases, including fractional percentages."""
    folded = text.translate(_FULLWIDTH)  # One code point per original character.
    amounts = []
    for match in _QUANTITY.finditer(folded):
        try:
            if match["den"] is not None:
                amount = 100 * _quantity_number(match["num"]) / _quantity_number(match["den"])
            elif match["top"] is not None:
                amount = 100 * _quantity_number(match["top"]) / _quantity_number(match["bottom"])
            elif match["tenths"] is not None:
                amount = 10 * _quantity_number(match["tenths"])
                rest = match["rest"]
                if rest:
                    if len(rest) != 1:
                        continue
                    suffix = 5 if rest == "半" else _quantity_number(rest)
                    amount += -suffix if match["tenths"].startswith(("-", "负")) else suffix
            elif match["pct"] is not None:
                amount = _quantity_number(match["pct"])
            else:
                amount = Fraction(50 if match["half"] == "一半" else 5)
        except (ValueError, ZeroDivisionError):
            continue
        amounts.append((text[match.start():match.end()], amount))
    return amounts


def extract_curtain_request(choose, text, *, reverse=False):
    """Ask the model which cited quantity, if any, is an immediate absolute target."""
    mentions = curtain_quantities(text)
    state = {"user_request": text, "device_kind": "窗帘"}
    options = [(i, f"立即把窗帘移到原话「{span}」所指的绝对终点（{value}%）。")
               for i, (span, value) in enumerate(mentions)]
    options.extend([
        ("speech", "回答或处理文字：查询、说明方法、复述、翻译或讨论，窗帘保持不动。"),
        ("defer", "否定、取消、假设或约定未来，当前不动窗帘。"),
        ("other", "只有相对位移或未指定唯一终点，或所指的是其他设备。"),
    ])
    if reverse:
        options.reverse()
    prompt = {"question": "根据整句话，屋主现在实际交办了哪一项？",
              "options": [description for _, description in options]}
    selected, elapsed = choose(state, prompt, [key for key, _ in options], require_full_input=True)
    if type(selected) is int and 0 <= selected < len(mentions):
        return mentions[selected][1], elapsed
    return None, elapsed


def curtain_position_in_scope(requested, observation, positions):
    """Apply the exact grant to the extracted value, without rounding or substituting."""
    positions = _positions(positions)
    if (not isinstance(requested, Fraction) or requested.denominator != 1
            or requested.numerator not in positions
            or observation.get("online") is not True or observation.get("calibrated") is not True):
        return None
    current, target = observation.get("position"), observation.get("target")
    if type(current) is not int or type(target) is not int or not 0 <= current == target <= 100:
        return None
    return requested.numerator if current != requested else None
