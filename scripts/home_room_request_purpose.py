"""Model-selected purpose for one employee utterance and a V4 room observation."""

from home_power_reference import _resolve, named_reference_question
from home_recovery_review import indexed_power_changes
from home_room_selection import group_scope_question, room_power_groups, room_state, select_room_action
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


def help_question(text):
    return {"员工原话": text}, "说明哪个操作才回答了这条提问？", {
        "recovery": "撤销灯具已完成的开关操作，按回执恢复",
        "lamp": "设置灯的开关、亮度或色温",
        "curtain": "调节窗帘的行程位置",
        "contact": "操作面板、指示背光或继电器通道",
        "other": "其他问题或无法确定主题",
    }


def select_purpose_action(text, room, completed, latest, choose, *, ground_kelvin=False, choose_pair=None,
                          ground_panel=False, route_pair=None):
    room_state(room)
    devices, receipts = indexed_power_changes(room["devices"], completed, latest)
    routing_votes = None
    if route_pair is not None and room_power_groups(room):
        routing_votes, elapsed = route_pair(purpose_question(text), group_scope_question(text, ground_panel))
        purpose = next(routing_votes)
    else:
        purpose, elapsed = choose(*purpose_question(text))
    if purpose == "undo_named":
        inputs, question, options = named_reference_question(text, room["devices"])
        index, cost = choose(inputs, question, options)
        return _resolve(devices, receipts, latest, options, index, elapsed + cost)
    if purpose == "undo_latest":
        return _resolve(devices, receipts, latest, {}, "previous", elapsed)
    if purpose == "help":
        topic, cost = choose(*help_question(text))
        return {"target": None, "action": "help_request", "topic": topic, "inference_ms": elapsed + cost}
    passive = {"text": "text_request", "hold": "hold", "rule": "future_rule"}
    if purpose in passive:
        return {"target": None, "action": passive[purpose], "inference_ms": elapsed}
    if purpose not in ("read", "operate"):
        raise ValueError("Unknown model-selected room purpose")
    plan = select_room_action(text, room, choose, include_inventory=purpose == "read", include_groups=True,
                              ground_kelvin=ground_kelvin and purpose == "operate", choose_pair=choose_pair,
                              panel_purpose=purpose if ground_panel else None,
                              prefetched_group=next(routing_votes) if routing_votes is not None else None)
    plan = {**plan, "inference_ms": elapsed + plan["inference_ms"]}
    if purpose == "read" and plan["action"] not in READ_ACTIONS:
        return {"target": None, "action": "clarify", "inference_ms": plan["inference_ms"]}
    return ground_curtain_position(plan, text, room, choose)
