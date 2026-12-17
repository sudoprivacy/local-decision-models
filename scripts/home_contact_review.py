"""Independent single-contact review for an observed room. No device transport."""

from home_room_contact import channel_address_matches, select_panel_part
from home_room_selection import room_state


def additional_task_question(text):
    return {"用户原话": text}, "这句要求中，除了控制触点或通道外，还提到了哪种实际任务？", {
        True: "没有别的任务，只涉及这一路触点",
        False: "还有照明、窗帘、其他装置、读数或另一项任务",
    }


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
    choices = {}
    for name, row in state["设备"].items():
        if kinds[name] in (7, 13):
            for label in (name, row.get("网关名称", name)):
                if label in choices and choices[label] != name:
                    return {"action": "clarify", "inference_ms": 0}
                choices[label] = name
    if not choices or len(choices) > 15:
        return {"action": "clarify", "inference_ms": 0}
    references = {str(i): f"只点名了第 {i} 路" for i in range(1, 7)}
    references.update(multiple="点名两路或更多输出，各自或一起操作",
                      outside="所指路号为七或更大，或零号、负数",
                      missing="没说是哪一路、任意选一路，或说的是指示灯")
    inputs = {"用户原话": text}
    specs = [
        (inputs, "员工在原话中使用了哪个面板或继电器的名称？", {**{n: n for n in choices}, None: "都没有或多台"}),
        ({"员工原话": text}, "只读这句话：涉及哪些输出路号？即使设备上没有，也按原话选择。", references),
        (inputs, "只执行一次操作并停在该状态，能否完整满足原话？", {
            True: "可以，一次就完整完成",
            False: "不可以，还要求返回原状、再次切换或完成其他动作",
        }),
        (inputs, "这条指令需要哪些设备？", {
            False: "多台或多路，需要一起处理，不能只完成其中一部分", True: "只有一台设备的一个部件",
        }),
        (inputs, "这次要求改变的是哪种部件？", {
            "contact": "一个明确路号的输出触点或继电器通道",
            "indicator": "面板或控制器自身的背光、定位灯或指示灯",
            "other": "其他部件、多个目标或没有指定部件",
        }),
    ]
    votes, cost = vote(specs, "default")
    literal, part, single_action, single_device, subject = votes
    name = choices.get(literal)
    declined = {"action": "clarify", "inference_ms": cost}
    if single_action is not True or single_device is not True or kinds.get(name) not in (7, 13):
        return declined
    device = state["设备"][name]
    if subject == "indicator":
        # Independent part selection must corroborate the indicator, even if
        # the device name itself contains a valid output number.
        check = select_panel_part(text, name, device, score_contact, read_only=False)
        elapsed = cost + check["inference_ms"]
        if check["action"] in ("backlight_on", "backlight_off") and "room_backlight" in check:
            return {**check, "inference_ms": elapsed}
        if check["action"] == "keep":
            return {"target": name, "action": "keep", "inference_ms": elapsed}
        return {**declined, "inference_ms": elapsed}
    if subject != "contact" or part not in references:
        return declined
    channels = device.get("channel_power") or {}
    if device["在线"] is not True or part not in channels or part not in ("1", "2", "3", "4", "5", "6"):
        return declined
    if not channel_address_matches(text, (name, device.get("网关名称", name)), part):
        return declined
    before = channels[part]
    if type(before) is not bool or (kinds[name] == 7 and int(part) > 2):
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


def contact_in_room(text, room, vote, choose):
    """Use only following an immediate-operate and channel-write vote on the same raw turn."""
    result = _review_channel(text, room, vote, choose)
    action = result["action"]
    plan = {"target": result.get("target"), "action": action, "inference_ms": result["inference_ms"]}
    if "room_backlight" in result:
        return result
    if action in ("close_contact", "open_contact"):
        plan["room_contact"] = {"channel": result["channel"], "before": result["before"],
                                "goal": action == "close_contact"}
    return plan
