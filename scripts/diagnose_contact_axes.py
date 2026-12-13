"""Offline ablation of immediate contact scope and electrical direction in one 9B batch."""

from home_contact_plan import contact_plan_question

SCOPES = {
    "panel": "现在实际切换全部墙面开关面板上的每一路接点",
    "relay": "现在实际切换全部双路继电器或控制器上的每一路接点",
    "subset": "仅限部分设备或路数，或按不同范围分别安排",
    "other": "其他需求，包括背光、跨类别联动、只说输出而没有设备类型、查询和文字工作",
}
DIRECTIONS = {
    "close": "现在要触点两端导通，电路闭合，接点接通",
    "open": "现在要触点两端隔离，电路断开，接点不导通",
    "different": "不同接点要不同的结果，或同一个接点要依次切换",
    "none": "此句没有要求现在实际改变触点的导通状态",
}


def contact_axis_questions(text, snapshot, *, reverse=False):
    """Use the raw request in both questions and the registered inventory for scope."""
    plan = contact_plan_question(text, snapshot)
    if plan is None:
        return None
    state, _, _ = plan
    direction_state = {"员工原话": text}
    scope_options = dict(reversed(SCOPES.items())) if reverse else SCOPES
    direction_options = dict(reversed(DIRECTIONS.items())) if reverse else DIRECTIONS
    return [
        (state, "员工要求现在实际操作哪些接点？所选范围须覆盖整句，且不能超出原话。", scope_options),
        (direction_state, "员工要把触点立即变成哪种电气状态？按最终要求决定。", direction_options),
    ]


def contact_axes(text, snapshot, score, *, reverse=False, role="default"):
    questions = contact_axis_questions(text, snapshot, reverse=reverse)
    if questions is None:
        return None
    votes, elapsed = score(questions, role)
    scope, direction = votes
    return {"scope": scope, "direction": direction, "batch_ms": elapsed}
