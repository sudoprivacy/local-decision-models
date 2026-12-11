"""Model-selected purpose for one employee utterance and a V4 room observation."""

from home_power_reference import _resolve, named_reference_question
from home_recovery_review import indexed_power_changes
from home_room_selection import room_state, select_room_action
from home_room_write_intent import ground_curtain_position

PURPOSES = {
    "operate": "现在按话中的要求实际操作设备，可以是单件或整组",
    "undo_named": "现在还原指定灯具之前做过的开关操作，以该灯的回执为准",
    "undo_latest": "现在撤销最后完成的开关操作，以操作顺序为准",
    "read": "取得现场的实际读数、设备清单或当前状态",
    "help": "解释操作办法、含义、可行性或效果，为提问者提供说明",
    "text": "只处理一段文字，例如抄写、翻译、记录、润色或编写示例",
    "hold": "维持现状、取消意向或等待以后另行指示",
    "rule": "登记一个今后才在约定条件下触发的动作",
}
READ_ACTIONS = {"list_devices", "read", "read_lux", "read_motion"}


def purpose_question(text):
    return {"员工原话": text}, "这一轮交付什么才算完成员工的原话？", PURPOSES


def inventory_question(text):
    return {"员工原话": text}, "员工希望现在收到这里实际登记的设备清单吗？", {
        True: "需要查看本房间实际有哪些设备、可用设备或设备种类",
        False: "这次要的是说明、文字处理、延后、其他操作或其他读数",
    }


# This contract is used before there is a device observation. It can select
# an observation/operation, but cannot attest a device, state or permission.
SCOPED_ACTIONS = {
    "read": {
        "primary_state": "查看登记的演示灯当前状态",
        "inventory": "列出这处现场的设备清单或状态总览",
        "sensor_or_channel": "读指定传感器的照度或移动情况，或指定接点的通断",
        "curtain_read": "查询窗帘位置、运动情况或可用状态",
        "unsupported": "其他对象、指代不明或没有对应的读取操作",
    },
    "operate": {
        "primary_on": "立即点亮登记的演示灯",
        "named_power": "开关一盏按其他名字指定的灯",
        "channel_write": "改变指定面板或继电器的一路触点",
        "curtain_move": "立即把窗帘移动到所要求的位置",
        "other_device": "操作其余类别的设备，例如调节冷暖或启动家电",
        "unsupported": "涉及多个对象，或操作和目标不明确",
    },
    "undo_named": {
        "primary_restore": "登记角色是演示灯，要求恢复这盏演示灯",
        "named_restore": "点名了另一盏灯，要求根据那盏灯自己的记录恢复",
        "unsupported": "没有点名一个可确定的灯，或要恢复的并非电源",
    },
}


def scoped_request(text, choose):
    purpose, elapsed = choose(*purpose_question(text))
    if purpose not in PURPOSES:
        raise ValueError("Unrecognized request purpose")
    options = SCOPED_ACTIONS.get(purpose)
    if options is None:
        return purpose, purpose, elapsed
    operation, cost = choose({"员工原话": text}, "员工指的是哪项具体操作？", options)
    if operation not in options:
        raise ValueError("Unrecognized scoped request")
    if operation in ("other_device", "named_restore"):
        operation = "unsupported"
    return purpose, operation, elapsed + cost


def help_question(text):
    return {"员工原话": text}, "说明哪个操作才回答了这条提问？", {
        "recovery": "撤销灯具已完成的开关操作，按回执恢复",
        "lamp": "设置灯的开关、亮度或色温",
        "curtain": "调节窗帘的行程位置",
        "contact": "操作面板、指示背光或继电器通道",
        "other": "其他问题或无法确定主题",
    }


def select_read_action(text, room, choose):
    """The purpose head selected a read. Rank room inventory and devices in one vote."""
    from home_room_contact import select_panel_part

    state, kinds = room_state(room)
    options = {}
    for label, device in state["设备"].items():
        alias = device.get("网关名称", label)
        name = label if alias == label else f"{alias}（{label}）"
        options[label] = f"读取{name}的状态"
    # Thirteen devices, inventory, and clarification fit the sixteen JEV slots.
    inventory = ("room", "list_devices")
    options[inventory] = "列出房间里有哪些设备、设备类型或有哪些灯"
    options[None] = "所指设备或可读的属性不明确，需要追问"
    target, elapsed = choose({"员工原话": text, "各设备现态": state["设备"]},
                             "员工现在想查看哪台设备，还是要整个房间的清单？", options)
    if target == inventory:
        return {"target": "room", "action": "list_devices", "inference_ms": elapsed}
    if target is None:
        return {"target": None, "action": "clarify", "inference_ms": elapsed}
    device = state["设备"][target]
    if kinds[target] in (7, 13):
        result = select_panel_part(text, target, device, choose, read_only=True, include_read_part=True)
        result["inference_ms"] += elapsed
        return result
    action = "read"
    if kinds[target] == 138:
        readouts = {"read_lux": "查照度、环境明暗或勒克斯", "read_motion": "查是否有人或检测到移动",
                    "clarify": "所需读数不明确或超出传感器能力"}
        action, cost = choose({"员工原话": text, "设备": target, "当前状态": device},
                              "员工要求读取什么？", readouts)
        elapsed += cost
    return {"target": target, "action": action, "inference_ms": elapsed}


def select_purpose_action(text, room, completed, latest, choose, *, choose_purpose=None, ground_kelvin=False, choose_pair=None,
                          ground_panel=False, lamp_members=False, review_inventory=False, member_batch=None,
                          use_member_direction=False, score_reads_together=False):
    room_state(room)
    devices, receipts = indexed_power_changes(room["devices"], completed, latest)
    intent = choose_purpose or choose
    purpose, elapsed = intent(*purpose_question(text))
    if purpose == "undo_named":
        inputs, question, options = named_reference_question(text, room["devices"])
        index, cost = intent(inputs, question, options)
        return _resolve(devices, receipts, latest, options, index, elapsed + cost)
    if purpose == "undo_latest":
        return _resolve(devices, receipts, latest, {}, "previous", elapsed)
    if review_inventory and purpose in ("help", "hold"):
        wants_inventory, cost = intent(*inventory_question(text))
        elapsed += cost
        if wants_inventory is True:
            plan = select_room_action(text, room, choose, include_inventory=True, include_groups=True)
            elapsed += plan["inference_ms"]
            if (plan.get("target"), plan["action"]) == ("room", "list_devices"):
                return {**plan, "inference_ms": elapsed}
    if purpose == "help":
        topic, cost = intent(*help_question(text))
        return {"target": None, "action": "help_request", "topic": topic, "inference_ms": elapsed + cost}
    passive = {"text": "text_request", "hold": "hold", "rule": "future_rule"}
    if purpose in passive:
        return {"target": None, "action": passive[purpose], "inference_ms": elapsed}
    if purpose not in ("read", "operate"):
        raise ValueError("Unknown model-selected room purpose")
    if purpose == "read" and score_reads_together:
        plan = select_read_action(text, room, choose)
        return {**plan, "inference_ms": elapsed + plan["inference_ms"]}
    plan = select_room_action(text, room, choose, include_inventory=purpose == "read", include_groups=True,
                              ground_kelvin=ground_kelvin and purpose == "operate", choose_pair=choose_pair,
                              panel_purpose=purpose if ground_panel else None, lamp_members=lamp_members,
                              member_batch=member_batch if purpose == "operate" else None,
                              use_member_direction=use_member_direction)
    plan = {**plan, "inference_ms": elapsed + plan["inference_ms"]}
    if purpose == "read" and plan["action"] not in READ_ACTIONS:
        return {"target": None, "action": "clarify", "inference_ms": plan["inference_ms"]}
    return ground_curtain_position(plan, text, room, intent)
