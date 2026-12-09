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
