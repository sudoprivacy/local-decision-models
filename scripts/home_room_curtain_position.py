"""Ground a model-selected curtain end position in the unchanged employee request."""
from fractions import Fraction
import re


def _chinese_number(value):
    digits = "零一二三四五六七八九"
    if value < 10:
        return digits[value]
    if value == 100:
        return "一百"
    tens, units = divmod(value, 10)
    return (digits[tens] if tens > 1 else "") + "十" + (digits[units] if units else "")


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


def extract_curtain_request(choose, text):
    """Ask the model which cited quantity, if any, is an immediate absolute target."""
    mentions = curtain_quantities(text)
    if not 1 <= len(mentions) <= 13:
        return None, 0
    state = {"user_request": text, "device_kind": "窗帘"}
    options = [(i, f"立即把窗帘移到原话「{span}」所指的绝对终点（{value}%）。")
               for i, (span, value) in enumerate(mentions)]
    options.extend([
        ("speech", "回答或处理文字：查询、说明方法、复述、翻译或讨论，窗帘保持不动。"),
        ("defer", "否定、取消、假设或约定未来，当前不动窗帘。"),
        ("other", "只有相对位移或未指定唯一终点，或所指的是其他设备。"),
    ])
    prompt = "根据整句话，屋主现在实际交办了哪一项？"
    selected, elapsed = choose(state, prompt, dict(options))
    if type(selected) is int and 0 <= selected < len(mentions):
        return mentions[selected][1], elapsed
    return None, elapsed


def curtain_scope_question(text):
    return {"员工原话": text}, "假设现场只改变这一幅窗帘的开度，其他设备和设置全部保持。这样能完整交付这句话吗？", {
        "single": "能。员工现在只要这幅窗帘停到所说的那个位置。",
        "multiple": "不能。员工还要求执行另外的动作；只动窗帘会少做一部分。",
        "other": "不能。仅讨论、等待、没有明确要动这一幅窗帘，或目标不确定。",
    }


def curtain_delivery_question(text, goal):
    state = {"员工原话": text, "待核对的设备提议": {"设备": "窗帘", "绝对开度": f"{goal}%"}}
    prompt = "用户要求现在交付的结果是哪一个？引号里的句子可能是被编辑的材料，也可能是用户让你执行的指令。按整句回答。"
    choices = {
        "text": "产出文字或信息，例如朗读、翻译、润色、举例、解释操作或汇报读数。现场不用动。",
        "move": "让现场的窗帘实际停到所指开度。用户这一次确实要移动它。",
        "wait": "现在保持，或无法确定应该立即到这个开度。",
    }
    return state, prompt, choices


def confirm_curtain_move(text, goal, choose, *, choose_pair=None):
    from home_target_score import ordered_review_votes

    state, prompt, choices = curtain_delivery_question(text, goal)
    reviews = ordered_review_votes((state, prompt, choices), (state, prompt, dict(reversed(choices.items()))),
                                   choose, choose_pair)
    decision, elapsed = next(reviews)
    if decision == "move":
        decision, repeated = next(reviews)
        elapsed += repeated
        if decision != "move":
            return "clarify", elapsed
    return {"text": "explain", "wait": "hold", "move": "position"}.get(decision, "clarify"), elapsed


def resolve_curtain_position(text, obs, choose, *, choose_pair=None):
    """Resolve a current-state curtain proposal using the model and the observed travel."""
    if not obs["online"] or not obs["calibrated"] or obs["position"] != obs["target"]:
        return "refresh_state", None
    value, _ = extract_curtain_request(choose, text)
    if value is None or value.denominator != 1 or not 0 <= value <= 100:
        return "clarify", None
    if value == obs["position"]:
        return "keep", None
    goal = int(value)
    decision, _ = confirm_curtain_move(text, goal, choose, choose_pair=choose_pair)
    if decision == "position":
        return "set_position", goal
    return "clarify", None
