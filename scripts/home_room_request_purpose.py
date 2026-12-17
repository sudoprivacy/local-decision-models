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


def scene_request_questions(text, title):
    """Ask about the recipient and timing alongside the original, unscoped purpose."""
    if not title or text == title or text.count(title) != 1:
        raise ValueError("Expected the full utterance and a single nominated title")
    original = purpose_question(text)
    state = {"员工原话": text, "场景名称": title,
             "说明": "这是已登记的完整场景。只有要求本助手现在切换时才按立即执行理解，暂缓、转述、改写和预约需分开判断。"}
    return [
        original,
        (state, original[1], original[2]),
        (state, "原话是委托助手现在就执行这个场景吗？",
         {"now": "要求当前助手立即启用这套场景", "wait": "不要求现在就运行这套场景"}),
        ({"原话": text, "已保存的场景": title}, "谁在要求执行场景？",
         {"relay": "是在引用或转达他人的要求", "self": "用户本人给当前助手的明确请求", "none": "并没有委托助手去执行"}),
        ({"员工原话": text, "已登记场景": title}, "这句话对执行时间的要求是什么？",
         {"later": "在将来或其他条件下再触发", "now": "说完就执行，不要再等", "none": "本次并未要求助手执行"}),
    ]


def scene_qualifier_questions(text, title):
    before, _, after = text.partition(title)
    return [
        ({"用户原话": text, "已登记的原名": title, "原名后紧跟着": after},
         "原名以后的部分，会不会把要求变成运行原场景以外的事情？",
         {"other": "要运行的对象被限定、附加内容或另有所指", "same": "明确就是原场景本身", "unclear": "不能确认"}),
        ({"场景": title, "前文": before, "后文": after, "原话": text},
         "这个场景名称后面附加了什么？",
         {"part": "名称的一部分或另一个对象", "end": "普通语气、动作或标点，用户要运行原场景", "none": "没有要求运行原场景"}),
        ({"员工原话": text, "候选": title, "余下的原文": after},
         "员工是直接操作这个已登记场景，还是指从它派生的另一个东西？",
         {"derived": "以它为基础的其他事物", "base": "原来这一套场景本身", "none": "无法判断或无关"}),
    ]


def scene_delivery_questions(text, title):
    state = {"用户原话": text, "已登记场景": title}
    return [
        (state, "根据这句话，要把本次场景委托给谁？",
         {"me": "要求你本人现在执行", "person": "转述、引用或委托其他人", "empty": "没有要求执行"}),
        (state, "是约定将来满足某个条件再启动，还是现在执行？没有明确未来的时间或条件时不要创建自动化。",
         {"future": "有具体将来时间或条件，要求到时执行", "now": "直接运行现有场景", "none": "没有委托任何执行"}),
        (state, "用户想要怎么处理已登记的整套场景？",
         {"rule": "安排预约、修改下次运行规则", "run": "马上启动一次，沿用当前设定", "other": "查看、咨询、引用、转达或不运行"}),
    ]


def scene_command_review(text, title):
    """Check a nominated title against the unmodified turn, including longer alternatives."""
    if not title or text.count(title) != 1:
        return None
    start = text.index(title)
    end = start + len(title)
    spans = {title: title}
    for size in range(1, 6):
        for part in (text[start:end + size], text[max(0, start - size):end]):
            spans[part] = part
    spans[None] = "没有明确指定执行的场景名称"
    checks = [
        ({"用户原话": text, "登记场景": title}, "这句话是谁在向谁下达执行指令？",
         {"relate": "引用、描述或转述的话", "direct": "当前用户直接要求本助手执行", "other": "其他情况或无法确定"}),
        ({"用户原话": text}, "原话里说出的完整场景名称是哪一个？注意区分名称和前后动词、语气词。", spans),
        ({"原话": text, "登记名称": title}, "用户要求按原样真正运行已保存的场景吗？",
         {"other": "测试、试验、模拟、改版、不同名称或所指不明", "run": "按原名实际启动原场景"}),
    ]
    if end < len(text):
        checks.append((
            {"整句": text, "原名": title, "原名后面的原文": text[end:]},
            "单看场景名之后的文字，是否还有限定、不同版本、测试或模拟的意思？",
            {"changed": "有额外限定或并非要求实际执行", "plain": "只补充了语气、动作或通用称呼，没有改变场景"},
        ))
    return checks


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
                          direction_pair=None, model_kelvin=False, compact_reads=False, room_pair=None,
                          corroborate_on=None):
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
    checks = {"room_pair": room_pair} if room_pair is not None and purpose == "operate" else {}
    plan = select_room_action(text, room, choose, include_inventory=purpose == "read", include_groups=True,
                              ground_kelvin=(ground_kelvin or model_kelvin) and purpose == "operate", choose_pair=choose_pair,
                              model_kelvin=model_kelvin,
                              panel_purpose=purpose if ground_panel else None, lamp_members=lamp_members,
                              member_batch=member_batch if purpose == "operate" else None,
                              use_member_direction=use_member_direction, group_pair=group_pair, direction_pair=direction_pair,
                              **checks)
    plan = {**plan, "inference_ms": elapsed + plan["inference_ms"]}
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
        initial = plan
        plan = ground_brightness(initial, text, room, brightness_request, choose, choose_pair)
        # "Keep" may already be the correct answer to a repeated power request.
        # A conflicting brightness guess must not be treated as a new command.
        if (initial["action"] == "keep" and plan["action"] == "clarify" and not brightness_request["amounts"]
                and use_member_direction and member_batch is not None and corroborate_on is not None):
            lamps = [d for d in room["devices"] if d["product_type"] == 3]
            target = devices.get(initial["target"])
            if (target and target["product_type"] == 3 and target["online"] is True
                    and target["state"].get("power") is True and corroborate_on()):
                votes, cost = member_batch(text, [d.get("display_name", d["label"]) for d in lamps])
                expected = ["turn_on" if d["label"] == initial["target"] else "preserve" for d in lamps]
                kept = initial if list(votes) == expected else plan
                plan = {**kept, "inference_ms": plan["inference_ms"] + cost}
    return ground_curtain_position(plan, text, room, intent)
