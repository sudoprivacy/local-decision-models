"""Experimental second room score that gives single lamps and lamp groups equal standing."""

from home_room_lamp_sets import lamp_scopes
from home_room_selection import select_room_action as select_initial


def select_room_action(text, snapshot, choose, *, include_groups=True, include_inventory=True):
    initial = select_initial(text, snapshot, choose, include_groups=include_groups, include_inventory=include_inventory)
    if initial["target"] != "group" or initial["action"] not in ("turn_on", "turn_off"):
        return initial
    lamps = [r for r in snapshot["devices"] if r["product_type"] == 3]
    by_name = {r.get("display_name", r["label"]): r["label"] for r in lamps}
    if len(by_name) != len(lamps):
        return initial
    scopes = lamp_scopes(list(by_name))
    if initial["group"] not in scopes or len(scopes) + len(lamps) + 3 > 16:
        return initial
    action = initial["action"]
    verb = "打开" if action == "turn_on" else "关闭"
    options = {}
    for name in by_name:
        options["single", name] = verb + "这一盏：" + name + "。其他灯保持不动"
    for group, affected in scopes.items():
        kept = [n for n in by_name if n not in affected]
        options["group", group] = verb + "这些灯：" + "、".join(affected) + "。保留：" + ("、".join(kept) or "无")
    options["passive"] = "现在没有要求实际改动灯光：只咨询、查询、引用、延后或制止"
    options["other"] = "操作方向不同，或原话要求其他设备、属性或范围"
    options["clarify"] = "不能确定现在要改哪一盏或者哪几盏"
    state = {"员工原话": text, "可区分的灯": list(by_name)}
    selected, ms = choose(state, "哪项符合原话？要区分只动一盏和只留一盏，核对这里的开关方向。", options)
    elapsed = initial["inference_ms"] + ms
    if selected in ("passive", "clarify", "other"):
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
    mode, key = selected
    if mode == "single":
        return {"target": by_name[key], "action": action, "inference_ms": elapsed}
    return {"target": "group", "action": action, "members": [by_name[n] for n in scopes[key]],
            "group": key, "inference_ms": elapsed}
