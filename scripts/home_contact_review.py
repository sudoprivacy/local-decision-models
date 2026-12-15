"""Offline, independent single-contact review. No gateway or execution capability."""

from home_room_selection import SPECIAL, group_scope_question, room_state


def review_contact(text, snapshot, scorer):
    """Score an independent proposal, without an upstream label, direction or channel hint."""
    purpose = scorer.request_purpose(text)
    elapsed = purpose["inference_ms"]
    if (purpose.get("purpose"), purpose.get("operation")) != ("operate", "channel_write"):
        return {"action": "clarify", "inference_ms": elapsed}

    def choose(state, question, options):
        spec = {"question": question, "options": list(options.values())}
        return scorer.choose(state, spec, list(options), require_full_input=True)

    result = _review_channel(text, snapshot, scorer.option_votes, choose)
    return {**result, "inference_ms": result["inference_ms"] + elapsed}


def _review_channel(text, snapshot, vote, score_contact):
    """Resolve a single output without being given the earlier model's selection."""
    state, kinds = room_state(snapshot)
    choices = {name: "选择" + name for name in kinds}
    references = {str(i): f"只点名了第 {i} 路" for i in range(1, 7)}
    references.update(multiple="点名两路或更多输出，各自或一起操作",
                      outside="所指路号为七或更大，或零号、负数",
                      missing="没说是哪一路、任意选一路，或说的是指示灯")
    inputs = {**state, "用户原话": text}
    specs = [
        group_scope_question(text, True),
        (inputs, "根据全室状态，应该针对哪台设备，还是需要其他处理？", {**choices, **SPECIAL}),
        ({"员工原话": text}, "只读这句话：涉及哪些输出路号？即使设备上没有，也按原话选择。", references),
    ]
    votes, cost = vote(specs, "default")
    group, name, part = votes
    declined = {"action": "clarify", "inference_ms": cost}
    if group is not False or kinds.get(name) not in (7, 13) or part not in references:
        return declined
    device = state["设备"][name]
    channels = device.get("channel_power") or {}
    if device["在线"] is not True or part not in channels or part not in ("1", "2", "3", "4", "5", "6"):
        return declined
    before = channels[part]
    if type(before) is not bool:
        return declined
    context = {"user_request": text, "device": name, "channel": int(part),
               "current_contact": "闭合" if before else "断开"}
    actions = {"close_contact": "将指定通道的触点从断开改为闭合",
               "open_contact": "将指定通道的触点从闭合改为断开",
               "keep": "当前触点已处于要求的状态，保持不变",
               "clarify": "请用户明确指定设备、通道和目标状态"}
    action, time_ms = score_contact(context, "根据原话和当前触点状态，下一步应如何处理这一通道？", actions)
    if action not in actions or action == "clarify":
        return {**declined, "inference_ms": cost + time_ms}
    if (action == "close_contact" and before) or (action == "open_contact" and not before):
        action = "keep"
    return {"action": action, "target": name, "channel": int(part), "before": before,
            "inference_ms": cost + time_ms}
