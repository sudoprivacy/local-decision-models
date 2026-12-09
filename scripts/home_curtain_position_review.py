"""Read-only comparison of explicit curtain positions using the residential scorer."""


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
