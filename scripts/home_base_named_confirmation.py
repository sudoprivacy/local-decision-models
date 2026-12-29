"""Target-aware confirmation experiments on the original power-on question.

An ordered question pair is built for each mentioned light observed off.
All registered names and states are provided independently of the proposal.
No approval, live credentials or device transport.
"""

from __future__ import annotations

from ldm.mentor import joint_power, power_binding

ARMS = ("current", "name", "explicit", "pair")


def questions(text, states, target, *, source, arm):
    """Compare the identical question, name-only, explicit and two-role variants."""
    if (
        type(states) is not dict
        or any(type(value) is not bool for value in states.values())
        or states.get(target) is not False
        or arm not in ARMS
    ):
        raise ValueError("invalid_off_target")
    names = tuple(states)
    batch = power_binding.targeted(text, names, target, source=source, explicit=arm == "explicit")
    if arm == "current":
        return power_binding.prompt_batch(source(text))
    if arm != "pair":
        return power_binding.prompt_batch(batch)
    left, right = joint_power._targets(text, names)
    other = right if left == target else left
    state = {
        "员工原话": text,
        "本题灯具": target,
        "设备当前电源": "关",
        "另一盏灯": other,
        "另一盏当前电源": "开" if states[other] else "关",
    }
    ask = f"看完整句话，用户现在只要求打开{target}，同时让{other}保持原样吗？"
    choices = {
        "power": f"现在打开{target}，不调整{other}",
        "other": "不是这组操作，或者有其他要求、未到时间、不是立即执行",
    }
    return power_binding.prompt_batch(((state, ask, choices), (state, ask, dict(reversed(choices.items())))))
