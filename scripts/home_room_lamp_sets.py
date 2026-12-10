"""Candidate lamp sets and model questions for the offline R20 comparison."""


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
