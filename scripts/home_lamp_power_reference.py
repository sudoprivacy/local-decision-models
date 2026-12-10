"""Model-selected power direction and scope, followed by an inventory-grounded reference."""

from home_room_lamp_sets import lamp_scopes


def power_question(text, lamps):
    modes = {
        "all": "房间内的每一盏灯",
        "except": "除了指明要保留的一盏，操作其余所有灯",
        "single": "只操作指明的一盏，其他灯都保持",
        "family": "只操作指明的一类灯，其他类别保持",
    }
    options = {(mode, action): verb + scope for mode, scope in modes.items()
               for action, verb in (("turn_on", "打开："), ("turn_off", "关闭："))}
    options["other"] = "要查询、解释、恢复、稍后处理，或操作其他设备或属性"
    options["clarify"] = "无法确定当前要改动哪些灯或要打开还是关闭"
    return ({"员工原话": text, "灯具当前电源": lamps}, "这句话现在要求哪种开关操作？区分被操作和被保留的灯。", options)


def reference_question(text, mode, names):
    if mode == "family":
        groups = {group: members for group, members in lamp_scopes(names).items()
                  if group.startswith("全部") and group != "全部灯具"}
        options = {group: "、".join(members) for group, members in groups.items()}
        question = "哪一组是这次要求操作的同类灯具？"
    else:
        if mode not in ("except", "single"):
            raise ValueError("Expected a model-selected reference type")
        options = {name: name for name in names}
        question = "哪一盏应保持原状，其余灯才是操作对象？" if mode == "except" else "只操作哪一盏灯？"
    options[None] = "没有唯一匹配的对象"
    return {"员工原话": text, "本房间灯具": names}, question, options


def select_power(text, room, choose):
    """Return (decision, time); a missing decision delegates to the other room capabilities."""
    rows = [r for r in room["devices"] if r["product_type"] == 3]
    by_name = {r.get("display_name") or r["label"]: r for r in rows}
    if not rows or len(by_name) != len(rows) or len(rows) > 15:
        return None, 0
    powers = {name: row["state"].get("power") for name, row in by_name.items()}
    selected, elapsed = choose(*power_question(text, powers))
    if selected == "other":
        return None, elapsed
    unclear = {"target": "clarify", "action": "clarify"}
    if selected == "clarify":
        return unclear, elapsed
    mode, action = selected
    names = list(by_name)
    group = "全部灯具"
    members = names
    if mode != "all":
        frame = reference_question(text, mode, names)
        if len(frame[2]) == 1:
            return unclear, elapsed
        ref, cost = choose(*frame)
        elapsed += cost
        if ref is None:
            return unclear, elapsed
        if mode == "single":
            members = [ref]
        elif mode == "except":
            group = "保留" + ref
            members = [name for name in names if name != ref]
        elif mode == "family":
            group = ref
            members = list(lamp_scopes(names)[ref])
        else:
            raise ValueError("Unexpected model-selected lamp scope")
    if not members or any(by_name[n].get("online") is not True or type(powers[n]) is not bool for n in members):
        return unclear, elapsed
    if len(members) == 1:
        name = members[0]
        return {"target": by_name[name]["label"], "action": "keep" if powers[name] == (action == "turn_on") else action}, elapsed
    return {"target": "group", "action": action, "group": group, "members": [by_name[n]["label"] for n in members]}, elapsed
