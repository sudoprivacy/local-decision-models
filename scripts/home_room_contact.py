"""Select a panel part and requested state from the original employee utterance."""

import re
import unicodedata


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


_CHANNEL_NUMBER = r"[+\-−负]?(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万]+)"
_CHANNEL_ADDRESSES = re.compile(
    rf"(?P<before>{_CHANNEL_NUMBER}(?:\s*[、，,和与及]\s*第?\s*{_CHANNEL_NUMBER})*)"
    rf"\s*(?:路|号输出|号触点|号通道|号接点)|(?:通道|回路|输出触点)\s*#?\s*(?P<after>{_CHANNEL_NUMBER})"
)


def channel_address_matches(text, names, part):
    """Check explicit channel arguments against the model's selection after target resolution."""
    message = unicodedata.normalize("NFKC", text)
    for name in sorted(set(names), key=len, reverse=True):
        if name:
            message = message.replace(unicodedata.normalize("NFKC", name), " ")
    for address in _CHANNEL_ADDRESSES.finditer(message):
        for token in re.findall(_CHANNEL_NUMBER, address.group("before") or address.group("after")):
            if token.isdecimal():
                number = token.lstrip("0") or "0"
            else:
                number = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6"}.get(token)
            if number != part:
                return False
    return True


def read_component_question(text, kind):
    context = {"员工原话": text}
    if kind == 138:
        options = {"read_lux": "查询照度（光线亮暗、多少 lx）",
                   "read_motion": "查询人体活动（有人经过、是否检测到移动）",
                   "clarify": "其他指标、多个指标或没有说明想查什么"}
        return context, "原话要查哪个传感器读数？", options
    options = {str(n): f"查询第{n}路触点的开、关或通断" for n in range(1, 7)}
    options.update(backlight="查询面板或控制器自身的背光、定位灯或指示灯",
                   overview="查询这台设备整体的状态，没有问具体部件",
                   clarify="其他读数、多个通道或所指不明")
    return context, "员工问的是哪个部件的状态？设备名中的数字属于名称，通道号另外指定。", options


def read_selected_component(text, target, device, kind, choose, elapsed):
    result = {"target": target, "action": "clarify", "inference_ms": elapsed}
    inputs = read_component_question(text, kind)
    part, cost = choose(*inputs)
    result["inference_ms"] += cost
    if part not in inputs[2]:
        raise ValueError("unknown readout")
    if kind == 138:
        result["action"] = part
    elif not channel_address_matches(text, (target, device.get("网关名称", target)), part):
        return result
    elif part == "overview" or (part == "backlight" and type(device.get("backlight_on")) is bool):
        result.update(action="read", panel_part=part)
    elif part in (device.get("channel_power") or {}):
        result.update(action="read", panel_part="channel", channel=int(part))
    return result
