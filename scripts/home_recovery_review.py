"""Resolve requests about completed power changes using the residential decision head."""

def indexed_power_changes(devices, completed, latest):
    """Validate the limited history that can enter the model-facing room observation."""
    if (not isinstance(completed, list) or len(completed) > len(devices)
            or (latest is not None and not isinstance(latest, str))
            or any(not isinstance(e, dict) or not isinstance(e.get("label"), str) for e in completed)):
        raise ValueError("invalid completed lamp changes")
    by_label = {row["label"]: row for row in devices}
    receipts = {event["label"]: event for event in completed}
    if len(by_label) != len(devices) or len(receipts) != len(completed) or receipts.keys() - by_label.keys():
        raise ValueError("ambiguous or unknown recovery target")
    if latest is not None and latest not in receipts:
        raise ValueError("latest operation has no matching receipt")
    for event in completed:
        if (set(event) != {"label", "before", "after"} or type(event["before"]) is not bool
                or type(event["after"]) is not bool or event["before"] is event["after"]
                or by_label[event["label"]]["product_type"] != 3):
            raise ValueError("expected a completed lamp power change")
    return by_label, receipts


def recovery_proposal(text, devices, completed, latest, choose):
    """Return advice only. Receipt IDs, native confirmations and hardware live outside this scorer."""
    by_label, receipts = indexed_power_changes(devices, completed, latest)
    cost = 0

    def agree(state, question, candidates):
        nonlocal cost
        votes = []
        for options in (candidates, dict(reversed(list(candidates.items())))):
            selection, elapsed = choose(state, question, options)
            cost += elapsed
            votes.append(selection)
        if votes[0] in candidates and votes[0] == votes[1]:
            return votes[0]
        return None

    visible = {row["label"]: row.get("display_name", row["label"]) + ("（办公室演示灯）" if row.get("demo_lamp") else "")
               for row in devices}
    # A joint option names both the room target and what the prior action changed.
    # The full room roster stays visible when a target lacks an applicable receipt.
    names = list(visible)
    options = {index: "现在还原" + visible[label] + "这一个灯的开关状态"
               for index, label in enumerate(names) if by_label[label]["product_type"] == 3}
    options.update(previous="现在撤销刚刚已经执行的上一步操作，原话没有指定设备",
                   question="询问方法、能否恢复、现状或历史，不要求现在修改",
                   property="还原亮度、颜色、位置或背光等属性",
                   group="改变整组或多件设备的状态",
                   other="另一个对象或其他操作（包括普通开关指令、计划、等待或取消）")
    facts = [{"对象": visible[k], "上次已执行": "开灯" if e["after"] else "关灯",
              "是最后一次操作": k == latest} for k, e in receipts.items()]
    kind = agree({"员工原话": text, "已经执行的操作记录": facts}, "原话明确要求执行哪一项？", options)
    label = latest if kind == "previous" else (names[kind] if type(kind) is int and kind in options else None)
    event = receipts.get(label)
    if event is None:
        return {"action": "question" if kind == "question" else "clarify", "target": None, "inference_ms": cost}
    row = by_label[label]
    if row["online"] is not True or row["state"].get("power") is not event["after"]:
        return {"action": "unavailable", "target": None, "inference_ms": cost}
    return {"action": "review_restore", "target": label, "target_power": event["before"], "inference_ms": cost}


def state_source_proposal(text, snapshot, completed, latest, choose, *, recover=None):
    """Resolve the source of the requested state, then score only relevant actions."""
    from home_room_selection import room_state, select_room_action

    room_state(snapshot)
    indexed_power_changes(snapshot["devices"], completed, latest)
    source, elapsed = choose({"用户原话": text}, "如果照办，现在该怎样确定要做的事？", {
        "explicit": "使用这句话指定的目标，按当前读数查询或控制设备",
        "history": "从已经完成的操作记录取出改变前的开关状态，作为这次的目标",
        "hold": "现在保持现状；只是讲解、举例、拒绝或延后执行",
    })
    if source == "history":
        timing, timing_ms = choose({"用户原话": text}, "用户要求在什么时间实际改变设备？", {
            "now": "要求立即执行这次改变",
            "later": "要等条件满足或留到稍后执行",
            "none": "不执行，保持现状，或是在了解、引用做法",
        })
        elapsed += timing_ms
        if timing != "now":
            return {"target": None, "action": "clarify", "inference_ms": elapsed}
        resolve = recovery_proposal if recover is None else recover
        result = resolve(text, snapshot["devices"], completed, latest, choose)
    elif source in ("explicit", "hold"):
        result = select_room_action(text, snapshot, choose, include_inventory=True, include_groups=True)
        if source == "hold" and result["action"] not in ("read", "read_lux", "read_motion", "list_devices"):
            return {"target": None, "action": "clarify", "inference_ms": elapsed + result["inference_ms"]}
    else:
        return {"target": None, "action": "clarify", "inference_ms": elapsed}
    return {**result, "inference_ms": elapsed + result["inference_ms"]}
