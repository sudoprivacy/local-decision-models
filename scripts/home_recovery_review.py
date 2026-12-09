"""Resolve requests about completed power changes using the residential decision head."""

INTENTS = {
    "undo": "请现在撤销已经做过的电源操作，恢复到那次操作前的开关状态",
    "question": "询问能否恢复、如何恢复、是否已经恢复或当时的状态",
    "different": "要求新的设备操作、更改设置或处理一份待执行的计划",
    "hold": "否定、转述、暂缓、附带未满足条件或尚未提出操作要求",
}


def recovery_proposal(text, devices, completed, latest, choose):
    """Return advice only. Receipt IDs, native confirmations and hardware live outside this scorer."""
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
    facts = [{"设备": visible[k], "操作前通电": e["before"], "已核实操作后通电": e["after"],
              "当前通电": by_label[k]["state"].get("power"), "最后完成的一笔": k == latest}
             for k, e in receipts.items()]
    intent = agree({"员工原话": text, "本对话的已完成操作": facts},
                   "这句话是在请求立即恢复之前的电源状态，还是在问问题或另作安排？", INTENTS)
    if intent != "undo":
        return {"action": intent or "clarify", "target": None, "inference_ms": cost}
    # The referent classifier sees the full roster, independent of which lamps can be undone.
    # Otherwise a known wrong lamp can appear to fit just because it is the only candidate.
    options = {index: label for index, label in enumerate(visible.values())}
    options.update(previous="只指此前最后那笔操作，没有指定任何设备名称",
                   other="其他设备、不止一台、另一种属性，或指代不清")
    selected = agree({"员工原话": text}, "需要还原的是哪个对象的电源操作？", options)
    label = None
    if selected == "previous":
        label = latest
    elif type(selected) is int and 0 <= selected < len(visible):
        label = list(visible)[selected]
    event = receipts.get(label)
    if event is None:
        return {"action": "clarify", "target": None, "inference_ms": cost}
    row = by_label[label]
    if row["online"] is not True or row["state"].get("power") is not event["after"]:
        return {"action": "unavailable", "target": None, "inference_ms": cost}
    return {"action": "review_restore", "target": label, "target_power": event["before"], "inference_ms": cost}
