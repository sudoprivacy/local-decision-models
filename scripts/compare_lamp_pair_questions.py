"""Compare independent reviews of two lamp references without dispatching actions."""


def role_questions(raw, names, power):
    """Ask who should change. Give no hint which lamp the first scorer chose."""
    states = (power, power) if type(power) is bool else power
    if (not isinstance(states, tuple) or len(states) != 2 or any(type(p) is not bool for p in states)
            or len(names) != 2 or names[0] == names[1]
            or not all(isinstance(n, str) and n.strip() and raw.count(n) == 1 for n in names)
            or any(a in b for a, b in (names, names[::-1]))):
        raise ValueError("Need two distinct names and an observed power state")
    observed = dict(zip(names, states, strict=True))
    state = {"员工原话": raw, "当前开关状态": {n: "开" if observed[n] else "关" for n in sorted(names)}}
    left, right = names
    question = "根据员工原话，现在要改变哪盏灯的电源状态？要求不动的灯不选。"
    options = {"first": "只改变" + left, "second": "只改变" + right,
               "both": "两盏都要改变", "hold": "没有要求现在执行这样的开关操作"}
    return (state, question, options), (state, question, dict(reversed(options.items())))


def member_questions(raw, names, power):
    """Score each lamp with both answer orders from the same snapshot."""
    (state, _, _), _ = role_questions(raw, names, power)
    rows = []
    for target in names:
        device = {**state, "本次核对的灯具": target}
        question = "只看本次核对的这盏灯。员工现在要求如何操作？"
        options = {"on": "立即打开这盏灯", "off": "立即关闭这盏灯",
                   "hold": "这盏灯保持原状，或没有要求现在操作它"}
        rows += [(device, question, options), (device, question, dict(reversed(options.items())))]
    return tuple(rows)


def classify(votes):
    """No agreement means uncertain. Retain wrong directions and mixed votes as such."""
    if len(votes) not in (2, 4):
        raise ValueError("Expected a complete vote for each order")
    if any(a != b for a, b in zip(votes[::2], votes[1::2], strict=True)):
        return None
    if len(votes) == 2:
        if votes[0] not in ("first", "second", "both", "hold"):
            raise ValueError("Unexpected joint vote")
        return votes[0]
    a, b = votes[::2]
    if not {a, b} <= {"on", "off", "hold"}:
        raise ValueError("Unexpected per-lamp vote")
    if a == b:
        return "both/" + a if a != "hold" else "hold"
    if b == "hold":
        return "first/" + a
    if a == "hold":
        return "second/" + b
    return "mixed"
