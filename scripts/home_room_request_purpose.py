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


def select_read_action(text, room, choose, *, compact=False):
    """Resolve a read without any prior matching of lamp or contact commands."""
    return select_room_action(text, room, choose, include_inventory=True, panel_purpose="read",
                              direct_read_target=True, compact_read=compact)


def select_purpose_action(text, room, completed, latest, choose, *, choose_purpose=None, ground_kelvin=False, choose_pair=None,
                          ground_panel=False, lamp_members=False, review_inventory=False, member_batch=None,
                          use_member_direction=False, score_reads_together=False, brightness_request=None, group_pair=None,
                          direction_pair=None, model_kelvin=False, catalog_power_batch=None, complete_group_power=False,
                          review_group_effect=False, independent_group_review=None, reuse_positions=None,
                          mixed_power=False, compact_reads=False, defer_uniform_ballot=False,
                          named_group_effects=False):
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
            if score_reads_together:
                plan = select_read_action(text, room, choose, compact=compact_reads)
            else:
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
        plan = select_read_action(text, room, choose, compact=compact_reads)
        return {**plan, "inference_ms": elapsed + plan["inference_ms"]}
    group_review = None
    if purpose == "operate" and independent_group_review is not None and catalog_power_batch is not None:
        from home_group_ballot import GroupPowerReview

        group_review = GroupPowerReview(text, room, independent_group_review, reuse_positions)
        proposal, cost = group_review.propose(
            catalog_power_batch, mixed_power=mixed_power, defer_uniform_ballot=defer_uniform_ballot,
        )
        elapsed += cost
        if proposal is not None:
            return {**proposal, "inference_ms": elapsed}
    plan = select_room_action(text, room, choose, include_inventory=purpose == "read", include_groups=True,
                              ground_kelvin=(ground_kelvin or model_kelvin) and purpose == "operate", choose_pair=choose_pair,
                              model_kelvin=model_kelvin,
                              panel_purpose=purpose if ground_panel else None, lamp_members=lamp_members,
                              member_batch=member_batch if purpose == "operate" else None,
                              use_member_direction=use_member_direction, group_pair=group_pair, direction_pair=direction_pair)
    conflict = None
    if mixed_power and group_review is not None:
        conflict, cost = group_review.fallback_conflict(plan, catalog_power_batch)
        elapsed += cost
    if conflict == "clarify":
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed + plan["inference_ms"]}
    # An impossible power-group recovery must not replace a named lamp
    # clarification. Its registered attribute review still needs that identity.
    recover_group = (plan["action"] == "clarify" or conflict == "review_sets") and (
        not mixed_power or group_review is None or group_review.can_recover_uniform_group()
    )
    if purpose == "operate" and recover_group and catalog_power_batch is not None:
        from home_lamp_catalog_power import recover_power_group

        recovered, cost = recover_power_group(
            text, room, catalog_power_batch, complete_plan=complete_group_power and conflict is None,
        )
        elapsed += cost
        if conflict == "review_sets":
            # A non-action from the general scorer does not support a write. Require
            # both explicit sets and the same independent complete positions before
            # considering the usual effect check. Never inherit a single target.
            plan = {"target": "clarify", "action": "clarify", "inference_ms": plan["inference_ms"]}
            if recovered is not None:
                plan = group_review.check_fallback({**plan, **recovered})
        elif recovered is not None:
            plan = {**plan, **recovered}
    if review_group_effect and purpose == "operate" and catalog_power_batch is not None:
        from home_lamp_group_menu import named_effect_questions, selected_group_effect_question

        question = selected_group_effect_question(text, room, plan)
        if question is not None:
            named = named_group_effects and mixed_power and group_review is not None
            specs = named_effect_questions(question) if named else [question]
            votes, cost = catalog_power_batch(specs)
            elapsed += cost
            effects = list(votes)
            if len(effects) != len(specs) or any(effect not in question[2] for effect in effects):
                raise ValueError("Unrecognized group power effect")
            effect = effects[0]
            if effect is None or any(v != effect for v in effects):
                return {"target": "clarify", "action": "clarify", "inference_ms": elapsed + plan["inference_ms"]}
            plan = {**plan, "action": effect}
    plan = {**plan, "inference_ms": elapsed + plan["inference_ms"]}
    if group_review is not None:
        plan = group_review.check_fallback(plan)
    if purpose == "read" and plan["action"] not in READ_ACTIONS:
        return {"target": None, "action": "clarify", "inference_ms": plan["inference_ms"]}
    if use_member_direction and plan["action"] in ("turn_on", "turn_off"):
        lamp = devices.get(plan["target"])
        if (lamp and lamp["product_type"] == 3 and lamp["online"] is True
                and lamp["state"].get("power") is (plan["action"] == "turn_on")):
            # The requested power goal is already satisfied. Feeding a generic
            # keep into brightness selection would discard that known intent.
            return {**plan, "action": "keep"}
    if purpose == "operate" and brightness_request is not None:
        from home_room_brightness import ground_brightness
        plan = ground_brightness(plan, text, room, brightness_request, choose, choose_pair)
    return ground_curtain_position(plan, text, room, intent)
