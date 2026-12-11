"""Room scoring contract used by V1–V3 clients before the addition of action history."""

import re

from home_room_selection import (
    BACKLIGHT_OPERATIONS, CONTACT_REQUEST, KINDS, OPEN_KELVIN, OPERATIONS, ROOM_INVENTORY,
    SPECIAL, contact_observation, lamp_setting, named_lamp_power_observation, room_state, unique_lamp,
)


def room_power_groups(snapshot):
    """Named sets from the registered inventory; keep offline members visible."""
    devices = snapshot["devices"]
    groups = {}
    for kind, name in ((3, "全部灯具"), (13, "全部开关面板"), (7, "全部双路继电器")):
        rows = [r for r in devices if r["product_type"] == kind]
        if len(rows) >= 2:
            groups[name] = rows
    families = {}
    for row in devices:
        if row["product_type"] == 3 and row.get("display_name"):
            name = re.sub(r"[\s_-]*[0-9]+$", "", row["display_name"]).strip()
            if name:
                families.setdefault("全部" + name, []).append(row)
    groups.update({name: group for name, group in families.items() if name not in groups})
    return groups


def select_power_group(text, snapshot, choose):
    groups = room_power_groups(snapshot)
    classes = {3: "灯", 13: "开关", 7: "继电器"}
    present = {kind: name for kind, name in classes.items()
               if any(rows[0]["product_type"] == kind for rows in groups.values())}
    category, class_ms = choose({"用户原话": text}, "用户点名的是哪种设备？", present)
    groups = {name: rows for name, rows in groups.items() if rows[0]["product_type"] == category}
    # A singleton family has no second alias to establish it as a category.
    # Offer it when the utterance names that family, alongside the whole class.
    groups = {key: rows for key, rows in groups.items() if len(rows) > 1 or key[2:] in text}
    if not groups:
        return {"target": "clarify", "action": "clarify", "inference_ms": class_ms}
    names = {g: [r.get("display_name", r["label"]) for r in rows] for g, rows in groups.items()}
    inputs = {"用户原话": text, "每组包含的设备": names,
              "房间设备分类": {"开关": "开关面板的各路触点，含单开和双键面板",
                               "继电器": "独立的双路控制器", "灯具": "照明设备，包括灯带和其他灯"}}
    choices = {g: g for g in names}
    if "全部开关面板" in choices:
        choices["全部开关面板"] = "所有开关或全部开关面板的触点"
    if "全部灯具" in choices:
        choices["全部灯具"] = "办公室所有的灯，不限灯具种类"
    choices["clarify"] = "点名的设备组合不在这些分组中"
    if len(groups) == 1:
        selected, = groups
        elapsed = 0
    else:
        selected, elapsed = choose(inputs, "按用户点名的类别，选择操作对象。开关指开关面板，灯具指灯。", choices)
    elapsed += class_ms
    if selected == "clarify":
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
    rows = groups[selected]
    if len(rows) == 1:
        intent, intent_ms = choose({"用户原话": text}, "用户是在询问如何操作，还是明确要求现在改变设备状态？",
                                   {"question": "询问操作方法、状态或可能性，或没有要求现在执行",
                                    "command": "要求现在执行一次具体的设备控制"})
        elapsed += intent_ms
        if intent != "command":
            return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
    lamps = rows[0]["product_type"] == 3
    operations = ({"turn_on": "现在打开这一组灯", "turn_off": "现在关闭这一组灯"} if lamps else
                  {"close_contact": "打开这组开关或继电器，即闭合触点",
                   "open_contact": "关闭这组开关或继电器，即断开触点"})
    if category == 7:
        operations = {"close_contact": "现在闭合这一组设备的触点", "open_contact": "现在断开这一组设备的触点"}
    action, ms = choose({"用户原话": text, "选中的组": selected}, "是否要现在操作这一整组？",
                        {**operations, "clarify": "查询、否定、转述、将来执行或需要进一步说明"})
    if action == "clarify":
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed + ms}
    return {"target": "group", "action": action, "group": selected,
            "members": [r["label"] for r in rows], "inference_ms": elapsed + ms}


def select_room_action(text, snapshot, choose, *, include_inventory=True, include_groups=False):
    state, kinds = room_state(snapshot)
    backlight = "背光" in text
    if backlight:
        for kind in (7, 13):
            if any(pt == kind and type(state["设备"][name].get("backlight_on")) is bool
                   for name, pt in kinds.items()):
                state["各类型能力"][KINDS[kind]] += list(BACKLIGHT_OPERATIONS.values())
    inputs = {**state, "用户原话": text}
    setting = lamp_setting(text)
    named = unique_lamp(setting[0], state["设备"]) if setting else None
    if named:
        inputs["原话中精确点名的灯"] = {"网关名称或标签": setting[0], "设备标签": named}
    devices = {name: "选择" + name for name in kinds}
    question = "根据全室状态，应该针对哪台设备，还是需要其他处理？"
    scope_ms = 0
    if include_groups and room_power_groups(snapshot):
        batch_scope, scope_ms = choose({"用户原话": text}, "请求属于哪一种操作范围？",
                                       {True: "批量操作：开关全部同类灯具；闭合或断开多个面板或继电器的触点",
                                        False: "其他请求：单个设备、查询、否定、将来执行或没有要求立即操作"})
        # A fully qualified contact address bounds the request to one channel.
        # Keep target and action scoring on the original utterance for that address.
        exact_contact = CONTACT_REQUEST.fullmatch(text.strip())
        if batch_scope is True and not exact_contact:
            batch = select_power_group(text, snapshot, choose)
            batch["inference_ms"] += scope_ms
            return batch
    if include_inventory:
        # The head has 16 slots. Score room scope against visible devices,
        # then use the original target distribution for all device requests.
        scopes = {**devices, ROOM_INVENTORY: "列出房间内已登记的设备清单",
                  None: "其他处理：需要澄清、设置未来规则或没有合适能力"}
        scope, elapsed_scope = choose(inputs, question, scopes)
        scope_ms += elapsed_scope
        if scope == ROOM_INVENTORY:
            return {"target": "room", "action": "list_devices", "inference_ms": scope_ms}
        if scope not in scopes:
            raise ValueError("unknown room scope")
    target, elapsed = choose(inputs, question, {**devices, **SPECIAL})
    action = target
    if target in kinds:
        options = {**OPERATIONS[kinds[target]], "keep": "保持当前状态", **SPECIAL}
        context = {**inputs, "选中的设备": target}
        question = "接下来应做什么？"
        if kinds[target] == 3:
            device = state["设备"][target]
            lamp = named_lamp_power_observation(text, target, state["设备"])
            power = device.get("power")
            can_compare = power is True or (power is False and OPEN_KELVIN.fullmatch(text.strip()))
            if setting and target == named and device["在线"] is True and can_compare:
                name, prop, goal = setting
                current = device.get(prop)
                brightness = prop == "brightness_percent"
                if type(current) is int and (1 <= current <= 100 if brightness else 2700 <= current <= 6500):
                    metric = "亮度（百分比）" if brightness else "色温（开尔文）"
                    context = {"用户原话": text, "设备": name, "属性": metric, "当前数值": current, "目标数值": goal}
                    question = "比较这盏灯的当前值和目标值，应采取哪个动作？"
                    options = {
                        ("brighten" if brightness else "cooler"): ("提高亮度" if brightness else "提高色温，调冷"),
                        ("dim" if brightness else "warmer"): ("降低亮度" if brightness else "降低色温，调暖"),
                        "keep": "当前数值等于目标数值，保持不变",
                        "clarify": "用户没有说清楚要调整的属性或目标值",
                    }
            elif lamp is not None:
                context = lamp
                question = "根据原话和这盏灯的当前电源状态，应如何处理？"
                options = {
                    "turn_on": "将这盏灯的电源从关改为开",
                    "turn_off": "将这盏灯的电源从开改为关",
                    "keep": "当前电源已处于要求的状态，保持不变",
                    "clarify": "请用户明确所需操作",
                }
        elif backlight and kinds[target] in (7, 13):
            device = state["设备"][target]
            # A request about indicator lighting must never choose a load contact.
            options = {**BACKLIGHT_OPERATIONS, "keep": "保持当前背光", **SPECIAL}
            if type(device.get("backlight_on")) is bool:
                context = {"用户原话": text, "选中的设备": target, "背光当前开启": device["backlight_on"]}
                question = "根据原话和当前背光状态，应如何处理这个设备的背光？"
            else:
                options = {"read": "查询背光状态", **SPECIAL}
        elif kinds[target] in (7, 13):
            contact = contact_observation(text, target, kinds[target], state["设备"][target])
            if contact is not None:
                context = contact
                question = "根据原话和当前触点状态，下一步应如何处理这一通道？"
                options.update(
                    close_contact="将指定通道的触点从断开改为闭合",
                    open_contact="将指定通道的触点从闭合改为断开",
                    keep="当前触点已处于要求的状态，保持不变",
                )
        action, t = choose(context, question, options)
        elapsed += t
    return {"target": target, "action": action, "inference_ms": scope_ms + elapsed}
