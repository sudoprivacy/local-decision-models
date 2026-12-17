"""Offline agreement between two ordered lamp references, member votes and purpose readout.

This module does not dispatch. Downstream purpose, scope, task, pause and power
reviews must still run. It never substitutes a device for the first room pick.
"""


def combined(names, positions, decision, group, members):
    if (not positions or len(positions) != 2 or len(set(positions)) != 2
            or any(type(i) is not int or not 0 <= i < len(names) for i in positions)):
        raise ValueError("Missing pair identity")
    if not decision or decision != members:
        return ["unclear"] * len(names)
    role, _, action = decision.partition("/")
    if group != role or role not in ("first", "second", "both") or action not in ("on", "off"):
        return ["unclear"] * len(names)
    chosen = {"first": positions[:1], "second": positions[1:], "both": positions}[role]
    return ["turn_" + action if i in chosen else "preserve" for i in range(len(names))]


def power_questions(raw, chosen, preserved):
    """Keep both answer orders and give the model the identity of the proposed target."""
    if (not chosen or not preserved or chosen == preserved
            or raw.count(chosen) != 1 or raw.count(preserved) != 1):
        raise ValueError("Expected two real references in the original request")
    state = {"员工原话": raw, "本次核对的灯具": chosen, "设备当前电源": "关", "另一个提到的灯具": preserved}
    question = "原话现在是否明确要求打开本次核对的这盏灯？"
    options = {"power": "现在打开" + chosen + "，另一盏灯不动",
               "other": "不符合，包括不操作它、两盏都动、暂缓、转述、提问或只调亮度"}
    return (state, question, options), (state, question, dict(reversed(options.items())))
