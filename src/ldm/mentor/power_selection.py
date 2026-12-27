"""Validate a complete single-lamp decision independently of any device authority."""

from .nine_wire import LAMPS


def checked_step(result, target, power, preserve):
    plan = result.get("计划")
    if (
        result.get("实物写入") is not False
        or result.get("云端调用") is not False
        or result.get("路径") not in ("本地 9B", "本地 9B → 本地 30B 对照")
        or "冲突" in result
        or not isinstance(plan, dict)
        or set(plan) != {"步骤", "保持原状"}
        or plan["保持原状"] != sorted(preserve)
        or type(plan["步骤"]) is not list
        or len(plan["步骤"]) != 1
    ):
        raise ValueError("incomplete_plan")
    step = plan["步骤"][0]
    if step != {"设备": target, "动作": "on" if power else "off", "值": None}:
        raise ValueError("different_goal")
    first = result["9B"]
    teacher = result["路径"] == "本地 9B → 本地 30B 对照"
    # Clarification is allowed only when a second local model supplies a complete,
    # independently reviewed plan. Never override a contradictory positive action.
    if first["动作"] == "clarify":
        if not teacher or first["候选"] is not None:
            raise ValueError("unresolved_intent")
        if "待确认目标" in first or "逐灯复核" in first:
            required = {name: "keep" for name in preserve}
            required[target] = "turn_on" if power else "turn_off"
            if first.get("待确认目标") != target or first.get("逐灯复核") != required:
                raise ValueError("unconfirmed_roles")
    elif first["动作"] != ("turn_on" if power else "turn_off") or first["候选"] != {
        "步骤": [step],
        "保持原状": [],
    }:
        raise ValueError("conflicting_intent")
    if preserve and not teacher:
        raise ValueError("missing_review")
    return step, teacher


def review_single(result, text, review, *, allowed=None):
    plan = result.get("计划")
    if type(plan) is not dict or type(plan.get("步骤")) is not list or len(plan["步骤"]) != 1:
        raise ValueError("not_single_power")
    step = plan["步骤"][0]
    if type(step) is not dict or step.get("动作") not in ("on", "off"):
        raise ValueError("not_single_power")
    name, power = step.get("设备"), step["动作"] == "on"
    if type(name) is not str or (allowed is not None and (name, power) not in allowed):
        raise ValueError("outside_scope")
    mentioned = frozenset(n for n in LAMPS if n in text)
    if name not in mentioned:
        raise ValueError("unnamed_target")
    preserve = mentioned - {name}
    checked, teacher = checked_step(result, name, power, preserve)
    # The reviewer gets no answer or permission hint. It can only veto.
    vote = review(text)
    if type(vote) is not dict or vote.get("power") is not power or vote != {"target": name, "power": power}:
        raise ValueError("independent_disagreement")
    return checked, teacher, preserve
