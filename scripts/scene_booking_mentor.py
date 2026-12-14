"""Translate one structured mentor choice into a scoped, one-shot MossWork cron proposal.

The caller supplies only scenes and bookings belonging to the current employee
conversation. This module neither registers jobs nor sends commands to devices.
"""
import json
from datetime import datetime

from home_registered_scene import scene_catalog
from home_scene_booking import future_instant, scene_cron_arguments


SYSTEM = """你是员工的场景预约助手。根据原话调用一个工具。场景目录、当前会话的预约和当地时间由服务器提供。
仅为明确委托的新建、改期、取消选择写工具。问题、教程、引用、提醒、周期规则、立即执行交回其他流程。
仅使用目录里的 ID。改期和取消必须唯一定位已有预约。缺场景、日期、早晚或预约有多个匹配时，选择 clarify；
未指明早晚的“六点”可能是早上或傍晚。24 小时制 HH:MM（如 06:00 或 18:00）是明确时间。
新时间必须在未来，用当地 YYYY-MM-DDTHH:MM。用户不需要再确认已明确的预约。"""


def _function(name, description, fields):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {
            "type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False,
        }
    }}


CLARIFICATIONS = {"scene": "你想预约哪个已登记场景？", "time": "请补充具体时间，包括日期和早晚。",
                  "booking": "你指的是哪一笔已有预约？"}


def request_messages(raw, scenes, bookings, now, *, pending=None):
    if not isinstance(raw, str) or not raw.strip() or now.utcoffset() is None:
        raise ValueError("missing original message or local clock")
    scene_catalog(scenes)
    context = {"当地参考时刻": now.isoformat(timespec="minutes"),
               "已登记场景": scenes, "会话内已有预约": bookings}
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


def native_proposal(calls, scenes, bookings, now):
    """Validate the response from chat completions. Bind execution to server-owned IDs."""
    if now.utcoffset() is None or not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("one tool choice and a site-local clock required")
    call = calls[0]
    if call.get("type") != "function":
        raise ValueError("unknown tool type")
    fn = call["function"]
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
