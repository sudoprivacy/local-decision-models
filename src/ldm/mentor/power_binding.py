"""Offline, target-bound power checks on the same text in a two-lamp request."""

from . import joint_power


def targeted(text, catalog, target, *, source, explicit=False):
    """Keep the two original answer orders. Never infer a goal or mark a target online."""
    if target not in joint_power._targets(text, catalog):
        raise ValueError("unmentioned_lamp")
    first, second = source(text)
    state, question, choices = first
    if (
        first[:2] != second[:2]
        or state != {"员工原话": text, "设备当前电源": "关"}
        or tuple(choices) != ("power", "other")
        or list(second[2].items()) != list(reversed(choices.items()))
    ):
        raise ValueError("unexpected_power_questions")
    bound = {**state, "选中灯具": target}
    if explicit:
        question = f"只看{target}。用户现在是否明确要求把{target}从关变为开？"
        choices = {
            "power": f"现在要求打开{target}的电源",
            "other": f"没有要求现在打开{target}，包括保持不变、只调亮度、其他设备、暂缓、定时、询问或转述",
        }
    return (bound, question, dict(choices)), (bound, question, dict(reversed(choices.items())))


def prompt_batch(specs):
    """Mirror the default adapter's choice format, without review labels."""
    return [
        dict(state=s, question={"question": q, "options": list(options.values())}, codes=list(options))
        for s, q, options in specs
    ]


def decision(votes):
    """Report the two votes separately from any access, routing or execution decision."""
    if (
        not isinstance(votes, (list, tuple))
        or len(votes) != 2
        or any(v not in ("power", "other", None) for v in votes)
    ):
        raise ValueError("invalid_power_ballot")
    if votes[0] == votes[1]:
        return votes[0]
    return None
