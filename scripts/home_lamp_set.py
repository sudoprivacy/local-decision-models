"""Build decision inputs from the registered lights for an immediate power request."""

from itertools import combinations


def power_request_question(text):
    return {"员工原话": text}, "如果只统一设置选中的灯具电源，本次能完整满足什么要求？", {
        "turn_on": "现在打开指定灯具，其他设备无需改变",
        "turn_off": "现在关闭指定灯具，其他设备无需改变",
        "none": "无需立即操作，或还要求其他动作，或表述不明确",
    }


def set_question(text, lights):
    # One of the sixteen slots is reserved for abstention.
    if not 1 <= len(lights) <= 4 or len(set(lights.values())) != len(lights):
        raise ValueError("expected one to four distinctly named lights")
    options = {}
    for count in range(1, len(lights) + 1):
        for group in combinations(lights, count):
            changed = "、".join(lights[key] for key in group)
            kept = "、".join(name for key, name in lights.items() if key not in group)
            options[tuple(sorted(group))] = f"操作{changed}，保留{kept}原状" if kept else f"操作全部灯具（{changed}）"
    options[()] = "没有合适的范围、并非现在操作、或只做这些不能完成整个要求"
    state = {"员工原话": text, "登记灯具": list(lights.values())}
    return state, "按整句原话，哪些灯是本次实际要设置电源的对象？", options


def member_question(text, lights, name):
    state = {"员工原话": text, "登记灯具": list(lights.values()), "当前核对的灯具": name}
    return state, "如果按原话做完所有事情，员工本次要求怎样处理当前这盏灯？", {
        "turn_on": "要求将当前这盏灯打开",
        "turn_off": "要求将当前这盏灯关闭",
        "keep": "设置别的灯，这盏灯保持原来开关",
        "none": "这次没有明确即时开关要求，或还需要其他设备或步骤",
    }


def reversed_options(spec):
    state, question, options = spec
    return state, question, dict(reversed(options.items()))


def lamp_selection(direction, votes):
    """An accepted per-lamp result must implement one complete power change."""
    if direction not in ("turn_on", "turn_off") or not votes:
        return None, []
    if any(value not in (direction, "keep") for value in votes.values()):
        return None, []
    targets = sorted(key for key, action in votes.items() if action == direction)
    return (direction, targets) if targets else (None, [])


def decision_questions(text, lights, strategy):
    questions = [power_request_question(text)]
    if strategy == "set":
        questions.append(set_question(text, lights))
    elif strategy == "member":
        questions.extend(member_question(text, lights, name) for name in lights.values())
    else:
        raise ValueError("unknown lamp decision strategy")
    return questions


def decision_from_votes(strategy, lights, votes):
    direction, *targets = votes
    if strategy == "set":
        members, = targets
        if direction in ("turn_on", "turn_off") and members:
            return direction, sorted(members)
        return None, []
    return lamp_selection(direction, dict(zip(lights, targets, strict=True)))
