"""Translate one structured mentor choice into a scoped, one-shot MossWork cron proposal.

The caller supplies only scenes and bookings belonging to the current employee
conversation. This module neither registers jobs nor sends commands to devices.
"""
import json
from datetime import datetime, timedelta

from home_registered_scene import scene_catalog
from home_scene_booking import future_instant, scene_cron_arguments


SYSTEM = """你处理一次性场景预约。在当前对话中作一个工具决定。
先看员工希望你此刻交付什么。只想获得说明、建议、列表或一段文字，选 delegate，
即使提到的场景、操作和时间都非常具体。请你直接代办的礼貌问句也可以是办理委托。
即时设备操作、通知提醒、条件触发和循环安排也选 delegate，交给对应能力处理。
只有员工委托你实际办理一次未来的场景预约，才进入预约流程。
把对前一个追问的答复结合原话理解。员工未委托或收回此次请求，保留已有预约，选 delegate。
委托清楚时，区分新建、改期、取消。用服务器提供的场景和已有预约 ID；改期、取消必须指向唯一预约。
只在委托成立但对象或未来执行时刻不足以确定时选 clarify，并给出缺项。
根据当地参考时刻、日历和已知预约计算目标时刻。一至十二点没有早晚可能有歧义，
而零点、明确早晚及 24 小时制 HH:MM 可直接换算。用 YYYY-MM-DDTHH:MM 表示当地时间。
各项都已确定时直接办理。"""


def _function(name, description, fields):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {
            "type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False,
        }
    }}


CLARIFICATIONS = {"scene": "你想预约哪个已登记场景？", "time": "请补充具体时间，包括日期和早晚。",
                  "booking": "你指的是哪一笔已有预约？"}


def booking_context(scenes, bookings, now):
    if now.utcoffset() is None:
        raise ValueError("missing local clock")
    scene_catalog(scenes)
    week = "一二三四五六日"
    dates = [now.date() + timedelta(days=offset) for offset in range(8)]
    return {"当地参考时刻": now.isoformat(timespec="minutes"),
            "近期日历": [f"{d.isoformat()} 星期{week[d.weekday()]}" for d in dates],
            "已登记场景": scenes, "会话内已有预约": bookings}


def request_messages(raw, scenes, bookings, now, *, pending=None):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("missing original message")
    context = booking_context(scenes, bookings, now)
    messages = [{"role": "system", "content": SYSTEM + "\n" + json.dumps(context, ensure_ascii=False)}]
    if pending is not None:
        original, field = pending
        if not isinstance(original, str) or not original.strip() or field not in CLARIFICATIONS:
            raise ValueError("incomplete prior clarification")
        messages.extend([{"role": "user", "content": original},
                         {"role": "assistant", "content": CLARIFICATIONS[field]}])
    messages.append({"role": "user", "content": raw})
    return messages


def booking_tools():
    date_field = {"type": "string", "description": "当地 YYYY-MM-DDTHH:MM"}
    return [
        _function("create_booking", "新建一次已登记场景的预约",
                  {"scene_id": {"type": "string"}, "local_time": date_field}),
        _function("move_booking", "改动已有预约的触发时间",
                  {"booking_id": {"type": "string"}, "local_time": date_field}),
        _function("cancel_booking", "删除指明的一条已有预约", {"booking_id": {"type": "string"}}),
        _function("clarify", "需要员工补足信息", {"field": {"type": "string", "enum": list(CLARIFICATIONS)}}),
        _function("delegate", "没有委托新的或已有的一次性场景预约操作", {}),
    ]


def review_request(messages, proposal, context):
    """Review a concrete candidate against the original utterance and conversation."""
    transcript = messages[1:]
    state = {"本地事实": context, "待核对的预约提议": proposal}
    system = (
        "你复核员工委托。对照完整对话核实上面的提议。"
        "只有用户明确让系统现在办理这项预约，且办理类型、对象、时刻都与该提议一致时，才选 accept。"
        "用户询问如何操作或要文案、建议、立即操作、提醒、周期任务或表示先别动，选 delegate。"
        "若正要预约但早晚、日期、场景或已有预约不唯一，选 clarify，并点明缺项。"
        "过去的预约时间或场景名称不能替用户决定新预约的早晚。若提议选错了业务或参数，选 reject。"
        "直接调用一个工具。\n"
    )
    return [{"role": "system", "content": system + json.dumps(state, ensure_ascii=False)}, *transcript]


def review_tools():
    return [_function("accept", "此项具体办理得到员工整句的明确委托，参数逐项准确", {}),
            _function("reject", "有办理意图，但提议的业务或参数有误", {}),
            _function("clarify", "员工委托不足以确定具体预约", {"field": {"type": "string", "enum": list(CLARIFICATIONS)}}),
            _function("delegate", "员工要的是其他帮助，保留已有预约", {})]


def reviewed_calls(original, review):
    if not isinstance(review, list) or len(review) != 1:
        return []
    call = review[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        return []
    fn = call.get("function")
    if not isinstance(fn, dict):
        return []
    try:
        args = json.loads(fn.get("arguments", ""))
    except (ValueError, TypeError):
        return []
    if fn.get("name") == "accept" and args == {}:
        return original
    if fn.get("name") in {"delegate", "clarify"}:
        return review  # These pass through normal schema validation before rendering.
    return []


def native_proposal(calls, scenes, bookings, now):
    """Validate the response from chat completions. Bind execution to server-owned IDs."""
    if now.utcoffset() is None or not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("one tool choice and a site-local clock required")
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        raise ValueError("unknown tool type")
    fn = call.get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not isinstance(fn.get("arguments"), str):
        raise ValueError("missing tool name or serialized arguments")
    name, args = fn["name"], json.loads(fn["arguments"])
    schemas = {item["function"]["name"]: item["function"]["parameters"] for item in booking_tools()}
    if name not in schemas or not isinstance(args, dict) or set(args) != set(schemas[name]["required"]):
        raise ValueError("invalid tool arguments")
    if not all(isinstance(v, str) for v in args.values()):
        raise ValueError("string arguments required")
    if name == "clarify":
        if args["field"] not in schemas[name]["properties"]["field"]["enum"]:
            raise ValueError("unknown clarification field")
        return None
    if name == "delegate":
        return None
    if name in {"move_booking", "cancel_booking"}:
        if sum(b["id"] == args["booking_id"] for b in bookings) != 1:
            raise ValueError("unknown or ambiguous booking in this conversation")
        if name == "cancel_booking":
            return ("cronjob_delete", {"cron_id": args["booking_id"]})
    local = datetime.strptime(args["local_time"], "%Y-%m-%dT%H:%M")
    if local.isoformat(timespec="minutes") != args["local_time"]:
        raise ValueError("non-canonical local time")
    instant = future_instant(local, now)
    if instant is None:
        raise ValueError("time is ambiguous, missing or in the past")
    if name == "move_booking":
        return ("cronjob_update", {"cron_id": args["booking_id"], "trigger": "date:" + instant.isoformat()})
    return ("cronjob_create", scene_cron_arguments(args["scene_id"], instant.isoformat(), scenes, now))
