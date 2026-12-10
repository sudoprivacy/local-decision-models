"""Build the registered room context and score target and action without any device transport."""

import re
from datetime import datetime

# Product types and field names are from the Yeelight normalizer. A channel's
# contact state does not identify the downstream load.
FIELDS = {
    3: ("power", "brightness_percent", "color_temperature_kelvin"),
    6: ("position_percent", "target_position_percent", "travel_calibrated", "fully_open_at_percent"),
    7: ("channel_power",),
    13: ("channel_power",),
    138: ("motion_detected", "illuminance_lux", "occupancy"),
}
KINDS = {3: "色温灯", 6: "窗帘", 7: "继电器", 13: "开关面板", 138: "移动照度传感器"}
BACKLIGHT_OPERATIONS = {
    "read": "查询背光状态",
    "backlight_on": "只开启设备自身背光",
    "backlight_off": "只关闭设备自身背光",
}
OPERATIONS = {
    3: {
        "read": "查询灯态",
        "turn_on": "开灯",
        "turn_off": "关灯",
        "brighten": "调亮",
        "dim": "调暗",
        "warmer": "调暖色温",
        "cooler": "调冷色温",
    },
    6: {"read": "查询位置", "open": "打开窗帘", "close": "关闭窗帘", "position": "设置指定位置"},
    7: {"read": "查询触点状态", "close_contact": "闭合指定触点", "open_contact": "断开指定触点"},
    13: {"read": "查询触点状态", "close_contact": "闭合指定触点", "open_contact": "断开指定触点"},
    138: {"read_lux": "查询照度", "read_motion": "查询移动情况"},
}
SPECIAL = {
    "clarify": "追问目标或意图",
    "future_rule": "设置将来执行的规则",
    "unsupported": "无合适设备或能力",
}
# Scope keys cannot collide with device labels, which are always strings.
ROOM_INVENTORY = ("room", "list_devices")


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


def select_power_group(text, snapshot, choose, *, contacts_only=False):
    groups = room_power_groups(snapshot)
    if contacts_only:
        groups = {name: rows for name, rows in groups.items() if rows[0]["product_type"] in (7, 13)}
    classes = {3: "灯", 13: "开关", 7: "继电器"}
    present = {kind: name for kind, name in classes.items()
               if any(rows[0]["product_type"] == kind for rows in groups.values())}
    category, class_ms = choose({"用户原话": text}, "用户点名的是哪种设备？", present)
    if category == 3:
        from home_room_lamp_sets import action_question, lamp_scopes, scope_question

        lamps = {r.get("display_name", r["label"]): r["label"] for r in snapshot["devices"]
                 if r["product_type"] == 3}
        scopes = lamp_scopes(list(lamps))
        # A scoring head can compare at most sixteen answers, including clarify.
        if len(lamps) == sum(r["product_type"] == 3 for r in snapshot["devices"]) and len(scopes) < 16:
            selected, scope_ms = choose(*scope_question(text, list(lamps), scopes))
            elapsed = class_ms + scope_ms
            if selected == "clarify":
                return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
            affected = list(scopes[selected])
            preserved = [name for name in lamps if name not in affected]
            action, action_ms = choose(*action_question(text, affected, preserved))
            elapsed += action_ms
            if action in {"turn_on", "turn_off"}:
                return {"target": "group", "action": action, "group": selected,
                        "members": [lamps[name] for name in affected], "inference_ms": elapsed}
            return {"target": "clarify", "action": "clarify", "request_purpose": action, "inference_ms": elapsed}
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


def room_state(snapshot):
    if not isinstance(snapshot, dict) or set(snapshot) != {"devices", "observed_at"}:
        raise ValueError("expected a registered room observation")
    if (
        not isinstance(snapshot["observed_at"], str)
        or datetime.fromisoformat(snapshot["observed_at"]).tzinfo is None
    ):
        raise ValueError("expected a timezone-aware gateway read time")
    if not isinstance(snapshot["devices"], list) or not 1 <= len(snapshot["devices"]) <= 13:
        raise ValueError("expected up to 13 devices in this office")
    devices = {}
    kinds = {}
    for row in snapshot["devices"]:
        required = {"label", "product_type", "online", "state"}
        if not isinstance(row, dict) or not required <= row.keys() <= required | {
            "display_name",
            "demo_lamp",
        }:
            raise ValueError("invalid registered device fields")
        name = row["label"]
        product = row["product_type"]
        if (
            type(product) is not int
            or product not in FIELDS
            or not isinstance(name, str)
            or not 1 <= len(name) <= 50
            or not name.isprintable()
            or name != name.strip()
            or name in devices
            or name in SPECIAL
        ):
            raise ValueError("unknown product type or ambiguous room label")
        online = row["online"]
        if online is not None and type(online) is not bool:
            raise ValueError("invalid online flag")
        props = row["state"]
        fields = FIELDS[product]
        if isinstance(props, dict) and product in (7, 13) and "backlight_on" in props:
            fields += ("backlight_on",)
        if not isinstance(props, dict) or set(props) - set(fields):
            raise ValueError("unexpected device state fields")
        for key, value in props.items():
            if value is None:
                continue
            if key == "channel_power":
                if not isinstance(value, dict) or not all(
                    channel in ("1", "2", "3", "4", "5", "6") and (state is None or type(state) is bool)
                    for channel, state in value.items()
                ):
                    raise ValueError("invalid channel states")
            elif key in {"power", "backlight_on", "travel_calibrated", "motion_detected", "occupancy"}:
                if type(value) is not bool:
                    raise ValueError("invalid switch or sensor value")
            elif type(value) not in (int, float) or not 0 <= value <= 1_000_000:
                raise ValueError("invalid numeric room reading")
        if online is not True:
            props = {}
        devices[name] = {"类型": KINDS[product], "在线": online, **{k: props.get(k) for k in fields}}
        if "display_name" in row:
            alias = row["display_name"]
            if (
                not isinstance(alias, str)
                or not 1 <= len(alias) <= 50
                or not alias.isprintable()
                or alias.strip() != alias
            ):
                raise ValueError("invalid display name")
            devices[name]["网关名称"] = alias
        if "demo_lamp" in row:
            if row["demo_lamp"] is not True or product != 3:
                raise ValueError("invalid demo lamp designation")
            devices[name]["演示灯"] = True
        kinds[name] = product
    return {
        "网关读取时间": snapshot["observed_at"],
        "设备": devices,
        "各类型能力": {KINDS[p]: list(OPERATIONS[p].values()) for p in sorted(set(kinds.values()))},
        "说明": "null 表示未知。触点与实际负载对应关系未知。未来规则不应立即执行。",
    }, kinds


CONTACT_REQUEST = re.compile(
    r"(?:请)?(?:闭合|断开)办公室(?:的)?((双路继电器|开关面板)[1-9][0-9]?)(?:的)?第([1-6])路(?:的)?(?:触点|接点)?[。！!]?"
)
LAMP_POWER = re.compile(r"(?:请)?(?:打开|关闭)(?:办公室(?:的)?)?([\w -]{1,50}?)[。！!]?")
LAMP_SETTING = re.compile(
    r"(?:请)?(?:把|将)?(?:办公室(?:的)?)?([\w -]{1,50}?)(?:的)?(亮度|色温)"
    r"(?:设置为|设为|调(?:整)?[为到至成])[ \t]*([0-9]{1,4})\s*([%％Kk]|开尔文)[。！!]?"
)


OPEN_KELVIN = re.compile(
    r"(?:请)?打开(?:办公室(?:的)?)?([\w -]{1,50}?)(?:(?:[ \t]+|[，,][ \t]*)(?:并(?:将)?)?|并(?:将)?)色温"
    r"(?:设置为|设为|调(?:整)?[为到至成])[ \t]*([0-9]{4})[ \t]*(?:[Kk]|开尔文)[。！!]?"
)


def lamp_setting(text):
    compound = OPEN_KELVIN.fullmatch(text.strip())
    if compound and compound[1] == compound[1].strip() and 2700 <= int(compound[2]) <= 6500:
        return compound[1], "color_temperature_kelvin", int(compound[2])
    match = LAMP_SETTING.fullmatch(text.strip())
    if not match:
        return None
    name, prop, value, unit = match.groups()
    value = int(value)
    if prop == "亮度" and unit in ("%", "％") and 1 <= value <= 100:
        return name, "brightness_percent", value
    if prop == "色温" and unit in ("K", "k", "开尔文") and 2700 <= value <= 6500:
        return name, "color_temperature_kelvin", value
    return None


def unique_lamp(name, devices):
    labels = [label for label, row in devices.items() if name in (label, row.get("网关名称"))]
    if len(labels) == 1 and devices[labels[0]]["类型"] == KINDS[3]:
        return labels[0]
    return None


def named_lamp_power_observation(text, target, devices):
    """Scope an immediate power request to the selected, uniquely named lamp."""
    match = LAMP_POWER.fullmatch(text.strip())
    if not match:
        return None
    name = match[1]
    row = devices[target]
    if unique_lamp(name, devices) != target or row["在线"] is not True or type(row.get("power")) is not bool:
        return None
    return {"user_request": text, "device": name, "current_power": "开" if row["power"] else "关"}


def contact_observation(text, target, kind, device):
    """Use a scoped observation only for the exact contact named in this turn."""
    match = CONTACT_REQUEST.fullmatch(text.strip())
    if not match or match[1] != target or device["在线"] is not True:
        return None
    expected_kind = 7 if match[2] == "双路继电器" else 13
    if kind != expected_kind or (kind == 7 and int(match[3]) > 2):
        return None
    channels = device.get("channel_power")
    closed = channels.get(match[3]) if isinstance(channels, dict) else None
    if type(closed) is not bool:
        return None
    return {
        "user_request": text,
        "device": target,
        "channel": int(match[3]),
        "current_contact": "闭合" if closed else "断开",
    }


def select_room_action(text, snapshot, choose, *, include_inventory=True, include_groups=False):
    state, kinds = room_state(snapshot)
    group_ms = 0
    if include_groups:
        from home_room_lamp_sets import joint_question, lamp_scopes

        lamp_rows = [row for row in snapshot["devices"] if row["product_type"] == 3]
        lamps = {row.get("display_name", row["label"]): row["label"] for row in lamp_rows}
        if len(lamps) == len(lamp_rows) and len(lamps) >= 2:
            names = list(lamps)
            scopes = lamp_scopes(names)
            contacts = any(sum(kind == contact for kind in kinds.values()) >= 2 for contact in (7, 13))
            frame = joint_question(text, names, scopes, contacts)
            if frame:
                decision, group_ms = choose(*frame)
                if isinstance(decision, tuple):
                    group, action = decision
                    return {"target": "group", "group": group, "members": [lamps[n] for n in scopes[group]],
                            "action": action, "inference_ms": group_ms}
                if decision == "contacts":
                    result = select_power_group(text, snapshot, choose, contacts_only=True)
                    result["inference_ms"] += group_ms
                    return result
                if decision in ("help", "hold"):
                    return {"target": "clarify", "action": "clarify", "request_purpose": decision,
                            "inference_ms": group_ms}
                if decision != "other":
                    raise ValueError("Unrecognized group choice")
                include_groups = False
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
    scope_ms = group_ms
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
