"""Score the employee's reference before binding it to an observed power transition."""

from home_recovery_review import indexed_power_changes


def reference_question(text, devices):
    lamps = [row for row in devices if row["product_type"] == 3]
    names = [row.get("display_name", row["label"]) + ("（办公室演示灯）" if row.get("demo_lamp") else "")
             for row in lamps]
    choices = {
        "current": "查询当前房间，或按照这句话指定的目标进行普通设备操作",
        "previous": "现在撤回时间上最近一次已执行的开关操作，涉及哪盏由操作记录决定",
        "hold": "暂缓、否定、询问撤销方法，或无法对应到一项可执行的操作",
    }
    choices.update({i: "现在恢复点名灯具的上次电源状态：" + name for i, name in enumerate(names)})
    return ({"员工原话": text, "房间灯具": names}, "按员工原话，这一轮该使用哪个目标？", choices)


def resolve_power_reference(text, room, completed, latest, choose):
    from home_room_selection import room_state, select_room_action

    room_state(room)
    devices, receipts = indexed_power_changes(room["devices"], completed, latest)
    state, question, choices = reference_question(text, room["devices"])
    reference, elapsed = choose(state, question, choices)
    if reference == "current":
        result = select_room_action(text, room, choose, include_inventory=True, include_groups=True)
        return {**result, "inference_ms": elapsed + result["inference_ms"]}
    return _resolve(devices, receipts, latest, choices, reference, elapsed)


def historical_reference(text, device_rows, completed, latest, choose, *, check_order=False):
    """Resolve a target after a separate 9B decision has established an immediate undo."""
    devices, receipts = indexed_power_changes(device_rows, completed, latest)
    state, question, choices = reference_question(text, device_rows)
    reference, elapsed = choose(state, question, choices)
    if check_order:
        other, extra = choose(state, question, dict(reversed(list(choices.items()))))
        elapsed += extra
        if other != reference:
            return {"action": "clarify", "target": None, "inference_ms": elapsed}
    return _resolve(devices, receipts, latest, choices, reference, elapsed)


def reference_kind_question(text):
    return {"员工原话": text}, "这句话现在要做哪件事？", {
        "named": "还原指定灯具过去的开关操作，按灯名找记录",
        "previous": "撤回最后完成的那一步，按时间找记录",
        "current": "处理普通设备查询或指令，目标不依赖过去的操作",
        "hold": "只解释、保持、稍后处理，或没有要求现在执行的动作",
    }


def named_reference_question(text, devices):
    lamps = [row for row in devices if row["product_type"] == 3]
    choices = {i: row.get("display_name", row["label"]) + ("（办公室演示灯）" if row.get("demo_lamp") else "")
               for i, row in enumerate(lamps)}
    choices["unknown"] = "没有唯一对应的灯"
    return {"员工原话": text}, "员工要求还原哪一盏灯？", choices


def resolve_split_reference(text, room, completed, latest, choose):
    """Score the type of reference before asking for the name of a particular lamp."""
    from home_room_selection import room_state, select_room_action

    room_state(room)
    devices, receipts = indexed_power_changes(room["devices"], completed, latest)
    kind, elapsed = choose(*reference_kind_question(text))
    if kind == "current":
        answer = select_room_action(text, room, choose, include_inventory=True, include_groups=True)
        return {**answer, "inference_ms": elapsed + answer["inference_ms"]}
    if kind == "named":
        state, question, choices = named_reference_question(text, room["devices"])
        index, name_ms = choose(state, question, choices)
        return _resolve(devices, receipts, latest, choices, index if type(index) is int else None, elapsed + name_ms)
    return _resolve(devices, receipts, latest, {}, "previous" if kind == "previous" else None, elapsed)



def requested_response_question(text):
    return {"员工原话": text}, "员工希望这一次得到什么结果？", {
        "explain": "得到文字答复：了解做法、询问是否可行或会有什么效果",
        "act": "让设备现在发生实际变化，完成所要求的操作",
        "hold": "维持原样：取消、留下以后做，或现在并未要求改变",
    }


def resolve_requested_response(text, room, completed, latest, choose, *, check_power_writes=False):
    """Check the requested response before applying a historical power transition."""
    plan = resolve_split_reference(text, room, completed, latest, choose)
    check_response = plan["action"] == "review_restore" or (
        check_power_writes and plan["action"] in ("turn_on", "turn_off")
    )
    if not check_response:
        return plan
    response, cost = choose(*requested_response_question(text))
    elapsed = plan["inference_ms"] + cost
    if response == "act":
        return {**plan, "inference_ms": elapsed}
    return {"target": None, "action": "question" if response == "explain" else "clarify",
            "inference_ms": elapsed}


def resolve_confirmed_reference(text, room, completed, latest, choose):
    """Cross-check the proposed undo target against the employee's own description."""
    plan = resolve_requested_response(text, room, completed, latest, choose)
    if plan["action"] != "review_restore":
        return plan

    lamps = [row for row in room["devices"] if row["product_type"] == 3]
    state, _, names = named_reference_question(text, lamps)
    choices = {key: name for key, name in names.items() if type(key) is int}
    choices["latest"] = "以操作先后为准，员工指的是最近操作的对象"
    choices["unresolved"] = "没有要求还原一个可以确定的对象"
    ref, cost = choose(state, "单凭员工原话，要按哪个对象查找之前的开关记录？", choices)
    expected = latest if ref == "latest" else None
    if type(ref) is int and ref in choices and list(choices.values()).count(choices[ref]) == 1:
        expected = lamps[ref]["label"]
    elapsed = plan["inference_ms"] + cost
    if expected == plan["target"]:
        return {**plan, "inference_ms": elapsed}
    return {"target": None, "action": "clarify", "inference_ms": elapsed}



def catalog_scope_question(text, mentions):
    state = {"员工原话": text, "原话中出现的灯名": list(dict.fromkeys(mentions.values()))}
    choices = {index: "仅查这盏灯的开关历史：" + name for index, name in mentions.items()}
    choices["previous"] = "查全屋的操作历史，按时间取最后一笔，不限灯名"
    choices["unresolved"] = "没有指明唯一可立即恢复的对象"
    return state, "应该在哪个范围内找要撤回的那笔操作？", choices


def resolve_catalog_reference(text, room, completed, latest, choose, *, scope_choose=None):
    """Ask which history to use when a proposed undo conflicts with a named lamp."""
    plan = resolve_requested_response(text, room, completed, latest, choose, check_power_writes=True)
    return check_catalog_scope(plan, text, room, completed, latest, choose if scope_choose is None else scope_choose)


def check_catalog_scope(plan, text, room, completed, latest, choose):
    """Recheck the scope of an actionable undo without changing the original intent decision."""
    if plan["action"] != "review_restore":
        return plan

    lamps = [row for row in room["devices"] if row["product_type"] == 3]
    mentions = {}
    for index, lamp in enumerate(lamps):
        names = [lamp.get("display_name") or lamp["label"]]
        if lamp.get("demo_lamp"):
            names.extend(["办公室演示灯", "演示灯"])
        matches = [name for name in names if name in text]
        if matches:
            mentions[index] = max(matches, key=len)
    if not mentions or (len(mentions) == 1 and lamps[next(iter(mentions))]["label"] == plan["target"]):
        return plan

    state, question, choices = catalog_scope_question(text, mentions)
    reference, elapsed = choose(state, question, choices)
    devices, receipts = indexed_power_changes(room["devices"], completed, latest)
    return _resolve(devices, receipts, latest, choices, reference, plan["inference_ms"] + elapsed)


def _resolve(devices, receipts, latest, choices, reference, elapsed):
    lamps = [row for row in devices.values() if row["product_type"] == 3]
    if reference == "previous":
        target = latest
    elif type(reference) is int and reference in choices and list(choices.values()).count(choices[reference]) == 1:
        target = lamps[reference]["label"]
    else:
        target = None
    event = receipts.get(target)
    if event is None:
        return {"action": "clarify", "target": None, "inference_ms": elapsed}
    device = devices[target]
    if device["online"] is not True or device["state"].get("power") is not event["after"]:
        return {"action": "unavailable", "target": None, "inference_ms": elapsed}
    return {"action": "review_restore", "target": target, "target_power": event["before"], "inference_ms": elapsed}
