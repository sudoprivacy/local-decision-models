"""Inventory-derived lamp sets and questions for room-level scoring."""


def lamp_scopes(names):
    """Derive possible sets from the lamp inventory without inspecting an utterance."""
    scopes = {"全部灯具": tuple(names)}
    families = {}
    for name in names:
        family = name.rstrip("0123456789").rstrip(" -_")
        if family and family != name:
            families.setdefault(family, []).append(name)
    for family, members in families.items():
        if 1 < len(members) < len(names):
            scopes["全部" + family] = tuple(members)
    if len(names) > 2:
        for excluded in names:
            scopes["保留" + excluded] = tuple(name for name in names if name != excluded)
    return scopes


def scope_question(raw, names, scopes):
    choices = {key: "操作" + "、".join(members) for key, members in scopes.items()}
    choices["clarify"] = "原话没有要求现在操作这些组合中的任意一个"
    return {"员工原话": raw, "本房间灯具": names}, "哪一份清单包含且只包含用户现在要求操作的灯？", choices


def action_question(raw, affected, preserved):
    state = {"员工原话": raw, "本次会操作": affected, "同类设备中会保持": preserved}
    choices = {
        "turn_on": "现在打开这一组灯，清单内每个设备都要改变到这个目标",
        "turn_off": "现在关闭这一组灯，清单内每个设备都要改变到这个目标",
        "help": "只需说明或回答问题，没有要求此刻执行",
        "hold": "取消、保持、只查状态、转述或将来安排",
        "different": "不能按这份清单整体执行；员工指定了例外或只想动其中一部分",
    }
    return state, "员工要求哪一项？选择执行时，范围和方向必须都与原话相符。", choices


def joint_question(raw, names, scopes, has_contact_group):
    """Score each feasible group and direction as one decision, including explicit exceptions."""
    options = {}
    for group, members in scopes.items():
        kept = [name for name in names if name not in members]
        subject = "、".join(members) if kept else "全屋每一盏灯"
        detail = "。保持原状：" + ("、".join(kept) if kept else "无")
        for action, verb in (("turn_on", "打开"), ("turn_off", "关闭")):
            options[group, action] = verb + subject + detail
    options["other"] = "查询现场或列清单，或对单台设备、亮度、色温、窗帘等做其他处理"
    options["help"] = "解释用法或回答假设问题，当前不操作设备"
    options["hold"] = "暂缓、撤回、仅处理文字或以后才执行，当前不操作设备"
    if has_contact_group:
        options["contacts"] = "批量操作多个开关面板或继电器的触点"
    if len(options) > 16:
        return None
    return {"员工原话": raw, "本房间灯具": names}, "根据员工整句原话，应执行哪项操作？核对开关方向和保持原状的例外。", options
