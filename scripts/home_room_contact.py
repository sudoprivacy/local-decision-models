"""Select a panel part and requested state from the original employee utterance."""


def select_panel_part(text, target, device, choose, *, read_only, include_read_part=False):
    channels = device.get("channel_power") or {}
    parts = {key: f"第 {key} 路输出触点" for key in sorted(channels)}
    if type(device.get("backlight_on")) is bool:
        parts["backlight"] = "面板本身的背光、定位灯或指示灯"
    parts["overview"] = "只查询设备总体状态"
    parts["unspecified"] = "没有明确指定一个现有部件，或所指的是别的设备或多个部件"
    common = {"员工原话": text, "设备": target, "设备别名": device.get("网关名称", target)}
    part, elapsed = choose(common, "员工所指的是这台设备的哪个部件？", parts)
    if part not in parts:
        raise ValueError("unknown model-selected panel part")
    decision = {"target": target, "action": "clarify", "inference_ms": elapsed}
    if device["在线"] is not True or part == "unspecified":
        return decision
    if part in channels and not read_only:
        # Resolve the utterance independently of the inventory so a missing
        # or second channel cannot silently turn into the closest existing one.
        references = {str(i): f"只点名了第 {i} 路" for i in range(1, 7)}
        references.update(multiple="点名两路或更多输出，各自或一起操作",
                          outside="所指路号为七或更大，或零号、负数",
                          missing="没说是哪一路、任意选一路，或说的是指示灯")
        reference, cost = choose({"员工原话": text}, "只读这句话：涉及哪些输出路号？即使设备上没有，也按原话选择。",
                                 references)
        decision["inference_ms"] += cost
        if reference != part:
            return decision
    if read_only:
        decision["action"] = "read"
        if include_read_part:
            decision["panel_part"] = "channel" if part in channels else part
        if part in channels:
            decision["channel"] = int(part)
        return decision
    if part == "overview":
        return decision
    light = part == "backlight"
    before = device["backlight_on"] if light else channels[part]
    if type(before) is not bool:
        return decision
    options = {
        "on": "现在让设备自身的指示灯亮起来" if light else "现在让该路触点闭合、线路接通",
        "off": "现在让设备自身的指示灯熄灭" if light else "现在让该路触点断开、线路不通",
        "read": "只查询现在的状态",
        "hold": "没有要求立即切换，或无法确定方向",
    }
    goal, cost = choose({**common, "所指部件": parts[part]}, "员工要求该部件达到什么状态？", options)
    if goal not in options:
        raise ValueError("unknown model-selected panel goal")
    decision["inference_ms"] += cost
    if goal in ("read", "hold"):
        decision["action"] = goal
        return decision
    after = goal == "on"
    if before == after:
        decision["action"] = "keep"
    elif light:
        decision["action"] = "backlight_on" if after else "backlight_off"
        decision["room_backlight"] = {"before": before, "goal": after}
    else:
        decision["action"] = "close_contact" if after else "open_contact"
        decision["room_contact"] = {"channel": int(part), "before": before, "goal": after}
    return decision
