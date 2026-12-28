"""Offline completeness checks for synthetic room plans. No access to a gateway."""

from . import joint_scope, local_teacher, nine_wire, pair_coverage, scope_evidence

_REQUEST = (
    "只审查用户原话，不执行。判断全部要求是否仅仅是当前房间的灯现在统一开、或者现在统一关。"
    "全部灯、排除例外、某些灯不动都可以，保持不动不算关灯。"
    "必须检查整句话到最后。涉及别的设备、混合开关方向、还有别的要求、亮度或场景、任选一盏、"
    "其他房间、等条件或时间、预约、转述、例子、假设、询问方法、查询或不明确，都选其他。"
    "“打开吊灯，台灯不动”属于只开灯，“吊灯和台灯都关并关上风扇”属于其他。"
)


def direction(text, *, complete=local_teacher._complete):
    joint_scope._scene(text, tuple(nine_wire.LAMPS))
    label = pair_coverage._category(text, complete, _REQUEST, ["只开灯", "只关灯", "其他"])
    return {"只开灯": "on", "只关灯": "off", "其他": None}[label]


def coverage(text, plan, *, complete=local_teacher._complete):
    """Check all other lamps. No partial match and no substitution on disagreement."""
    catalog = tuple(nine_wire.LAMPS)
    rest = joint_scope._scene(text, catalog)["r"]
    if (
        type(plan) is not dict
        or set(plan) != set(catalog)
        or any(value not in ("on", "off", "preserve") for value in plan.values())
        or len(set(plan.values()) - {"preserve"}) != 1
        or len({plan[n] for n in rest}) != 1
    ):
        raise ValueError("invalid_room_goals")
    opinion = scope_evidence.remaining(text, complete=complete)
    if opinion is None:
        return "unknown"
    if opinion != (plan[rest[0]] != "preserve"):
        return "conflict"
    return "consistent"


def screen(text, plan, *, complete=local_teacher._complete):
    """Reject extra effects, opposite power and unsubstantiated scope. Never add actions."""
    if not plan:
        return "no_plan"
    if direction(text, complete=complete) not in plan.values():
        return "request_conflict"
    return coverage(text, plan, complete=complete)
