"""Identify the commission before exposing individual cron jobs to the mentor."""
import json
from datetime import datetime

from home_registered_scene import scene_catalog
from home_scene_booking import future_instant
from home_scene_booking_training import calendar_matches
from scene_booking_clock import _clock_alternatives
from scene_booking_mentor import _function, native_proposal
from scene_booking_mentor_time import _call, bound_request


def dated_times(raw, now):
    entities = calendar_matches(raw, now)
    if len(entities) != 1:
        return ()
    instants = [datetime.fromisoformat(value) for value in entities[0]["times"]]
    # Weekday expressions can resolve to both the previous week and the next.
    # The earlier date is impossible for a future run. Keep all readings on the
    # remaining date so partial AM/PM ambiguity still goes through normal checks.
    instants = [value for value in instants if value.date() >= now.date()]
    if not instants or len({v.date() for v in instants}) != 1:
        return ()
    clocks = _clock_alternatives(raw, instants[0], now)
    normalized = sorted({v for v in instants if v.time() in clocks})
    if not normalized or any(v.second or future_instant(v, now) is None for v in normalized):
        return ()
    if len(normalized) > 1 and (len(normalized) != 2 or
                                (normalized[1] - normalized[0]).total_seconds() != 43200):
        return ()
    return tuple(v.isoformat(timespec="minutes") for v in normalized)


def scope_request(raw, scenes, now):
    choices = list(scene_catalog(scenes))
    field = {"type": "string", "enum": choices}
    context = {"当地时刻": now.isoformat(timespec="minutes"), "已有场景": scenes}
    messages = [
        {"role": "system", "content": "你在替员工决定是否办理未来一次场景执行。先判断用户要的是实际办理还是解释、写作。"
         "委托在未来再执行一次场景，应新增独立的执行；只有用户明确指向要被替换的旧预约，才可改动那一笔。"
         "一个已登记场景是可复用的配置，场景名本身不能指认有一笔旧预约要改。"
         "如果要改期，请摘录用户原话里指向那笔原预约的文字。询问方法、代写、取消或其他请求交回完整对话。"
         "只调用一个工具。\n" + json.dumps(context, ensure_ascii=False)},
        {"role": "user", "content": raw},
    ]
    return messages, [
        _function("add_run", "以后到点再运行一次已登记场景", {"scene_id": field}),
        _function("replace_run", "变更原已预订的一次执行", {"scene_id": field, "booking_reference": {
            "type": "string", "description": "逐字摘录原话中说明要更改一笔已有预约的短语"}}),
        _function("handoff", "保留已有预约，由其他能力处理", {})]


def scope_target(calls, raw, scenes, bookings, chat):
    name, args = _call(calls)
    catalog = scene_catalog(scenes)
    scene = args.get("scene_id")
    if not isinstance(scene, str) or scene not in catalog:
        return None
    if name == "add_run" and set(args) == {"scene_id"}:
        return "create_booking", scene
    if name != "replace_run" or set(args) != {"scene_id", "booking_reference"}:
        return None
    quote = args["booking_reference"]
    if not isinstance(quote, str) or not quote.strip() or quote not in raw or quote in catalog[scene][0]:
        return None
    choices = [job for job in bookings if job["scene_id"] == scene]
    if len(choices) == 1:
        return "move_booking", choices[0]["id"]
    if not choices:
        return None
    messages = [{"role": "system", "content": "只认领用户明确指认的一笔原预约。对象不唯一应移交。\n"
                 + json.dumps(choices, ensure_ascii=False)}, {"role": "user", "content": raw}]
    tools = [_function("identify", "指明原预约", {"booking_id": {"type": "string", "enum": [j["id"] for j in choices]}}),
             _function("handoff", "无法唯一认领", {})]
    chosen, values = _call(chat(messages, tools))
    if chosen == "identify" and set(values) == {"booking_id"} and any(values["booking_id"] == j["id"] for j in choices):
        return "move_booking", values["booking_id"]
    return None


def start_dated_booking(raw, owner, now, scenes, bookings, chat):
    """Offer a scoped date trigger or ask the one unresolved AM/PM question."""
    if len(owner) != 2 or not all(isinstance(x, str) and x.strip() for x in owner):
        raise ValueError("missing conversation owner")
    times = dated_times(raw, now)
    if not times:
        return "handoff", None, None
    messages, tools = scope_request(raw, scenes, now)
    scope = scope_target(chat(messages, tools), raw, scenes, bookings, chat)
    if scope is None:
        return "handoff", None, None
    op, target = scope
    field = "scene_id" if op == "create_booking" else "booking_id"
    if len(times) == 2:
        ask = "ask_create_time" if op == "create_booking" else "ask_move_time"
        call = [{"type": "function", "function": {"name": ask, "arguments": json.dumps({field: target})}}]
        state = bound_request(call, owner, raw, scenes, bookings, times, now)
        return ("clarify", state, None) if state else ("handoff", None, None)
    fn = {"name": op, "arguments": json.dumps({field: target, "local_time": times[0]})}
    return "propose", None, native_proposal([{"type": "function", "function": fn}], scenes, bookings, now)
