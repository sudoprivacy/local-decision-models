"""A mentor binds the operation before asking the employee to distinguish two times."""
from datetime import datetime
import json

from scene_booking_mentor import _function, booking_context, native_proposal
from scene_booking_pending import PendingTime, _consistent_times, _targets, possible_times, reply_clock_evidence
from home_scene_booking import future_instant


def time_binding_request(raw, scenes, bookings, now):
    times = possible_times(raw, now)
    if not times:
        return None
    context = booking_context(scenes, bookings, now)
    context["同一钟点的早晚解释"] = times
    messages = [
        {"role": "system", "content": "你是场景预约助理。员工明确定下一笔未来预约但没有说明早晚时，"
         "选择需补时间的新建或改期工具，保留唯一的对象。即使同一场景已有预约，再运行一次也可以新增。"
         "先判断这是不是现在请你代办。提问、引用、写文案、提醒、撤回、对象不清或其他任务均移交。"
         "每次调用一个工具。\n" + json.dumps(context, ensure_ascii=False)},
        {"role": "user", "content": raw},
    ]
    functions = []
    for name, field, ids, description in (
        ("ask_create_time", "scene_id", [x["id"] for x in scenes], "为这笔新增预约询问早晚"),
        ("ask_move_time", "booking_id", [x["id"] for x in bookings], "为改动这笔原预约询问早晚"),
    ):
        if ids:
            functions.append(_function(name, description, {field: {"type": "string", "enum": ids}}))
    functions.append(_function("handoff", "转交其他请求，保留原预约", {}))
    return times, messages, functions


def _call(calls):
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None, {}
    fn = calls[0].get("function")
    if calls[0].get("type") != "function" or not isinstance(fn, dict):
        return None, {}
    try:
        args = json.loads(fn.get("arguments", ""))
    except (ValueError, TypeError):
        return None, {}
    return (fn.get("name"), args) if isinstance(args, dict) else (None, {})


def bound_request(calls, owner, raw, scenes, bookings, times, now):
    name, args = _call(calls)
    schema = {"ask_create_time": ("create_booking", "scene_id"), "ask_move_time": ("move_booking", "booking_id")}
    if not isinstance(name, str) or name not in schema:
        return None
    operation, field = schema[name]
    if len(owner) != 2 or not all(isinstance(v, str) and v.strip() for v in owner):
        raise ValueError("missing conversation owner")
    if set(args) != {field} or not isinstance(args[field], str) or len(times) != 2 or now.utcoffset() is None:
        return None
    target = _targets(scenes, bookings).get((operation, args[field]))
    if target is None:
        return None
    return PendingTime(tuple(owner), raw, operation, args[field], target[0], tuple(times), now.tzinfo)


def time_reply_request(raw, pending):
    a, b = pending.times
    messages = [
        {"role": "system", "content": "员工在给一笔已绑定的预约补时间。只根据新答复判断。明确选定给出的某一时刻就调用 select_time。"
         "答复犹豫选 clarify。解释、改变日期、时刻、场景或业务，暂停或撤回，均选 handoff。禁止替员工改动原业务。"},
        {"role": "user", "content": pending.original},
        {"role": "assistant", "content": f"你指的是第一个时刻 {a}，还是第二个时刻 {b}？"},
        {"role": "user", "content": raw},
    ]
    tools = [_function("select_time", "选择问句里的一个时刻，继续原预约",
                       {"position": {"type": "integer", "enum": [1, 2]}}),
             _function("clarify", "继续等待明确时刻", {}), _function("handoff", "将最新整句移交处理", {})]
    return messages, tools


def _state_error(pending, owner, now, scenes, bookings):
    if not isinstance(pending, PendingTime) or pending.owner != tuple(owner):
        return "handoff"
    target = _targets(scenes, bookings).get((pending.operation, pending.target))
    if target is None or target[0] != pending.snapshot or now.utcoffset() is None:
        return "stale"
    return None


def finish_reply(calls, raw, pending, owner, now, scenes, bookings):
    error = _state_error(pending, owner, now, scenes, bookings)
    if error:
        return error, None
    name, args = _call(calls)
    if name != "select_time" or set(args) != {"position"}:
        return ("clarify" if name == "clarify" and not args else "handoff"), None
    position = args["position"]
    if type(position) is not int or position not in (1, 2):
        return "handoff", None
    clock = pending.times[position - 1]
    local_now = now.astimezone(pending.zone)
    if clock not in _consistent_times(pending.times, reply_clock_evidence(raw, local_now)):
        return "handoff", None
    if future_instant(datetime.fromisoformat(clock), local_now) is None:
        return "stale", None
    field = "scene_id" if pending.operation == "create_booking" else "booking_id"
    fn = {"name": pending.operation, "arguments": json.dumps({field: pending.target, "local_time": clock})}
    return "propose", native_proposal([{"type": "function", "function": fn}], scenes, bookings, local_now)

def booking_time_turn(raw, owner, now, scenes, bookings, chat, *, pending=None):
    """Handle a routed future request or its next reply; chat returns actual tool_calls.

    The host keeps pending only for this employee/thread. A handoff carries the
    current user turn into ordinary handling. Only a proposal may enter native cron.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("missing employee message")
    if pending is None:
        from scene_booking_scope import start_dated_booking
        outcome, waiting, proposal = start_dated_booking(raw, owner, now, scenes, bookings, chat)
    else:
        error = _state_error(pending, owner, now, scenes, bookings)
        if error:
            return error, None, None
        messages, tools = time_reply_request(raw, pending)
        outcome, proposal = finish_reply(chat(messages, tools), raw, pending, owner, now, scenes, bookings)
        waiting = pending if outcome == "clarify" else None
    if proposal is not None:
        proposal = review_time_proposal(raw, pending, proposal, now, scenes, bookings, chat)
        if proposal is None:
            return "handoff", None, None
    return outcome, waiting, proposal


def review_time_proposal(raw, prior, proposal, now, scenes, bookings, chat):
    """Independently verify an already formed proposal. Review cannot introduce a write."""
    if proposal is None:
        return None
    name, args = proposal
    if name not in {"cronjob_create", "cronjob_update"}:
        raise ValueError("expected one dated booking proposal")
    description = {"办理": "新增一笔、保留原预约" if name == "cronjob_create" else "变更一笔旧预约",
                   "当地时间": datetime.fromisoformat(args["trigger"].removeprefix("date:")).astimezone(now.tzinfo).isoformat(),
                   "对象": args.get("name", args.get("cron_id"))}
    description["当地参考时刻"] = now.isoformat(timespec="minutes")
    if name == "cronjob_update":
        matching = [job for job in bookings if job["id"] == args["cron_id"]]
        if len(matching) != 1:
            return None
        job = matching[0]
        description["对象"] = {"预约": job["id"], "场景": next(s["name"] for s in scenes if s["id"] == job["scene_id"]),
                             "原定时间": job["local_time"]}
    messages = [{"role": "system", "content": "独立核对员工现在是否委托了这次数据库变更。"
                 "先理解整句是咨询、举例、要求文字，还是现在委托办理。若员工在最新答复中改为新增或改动，"
                 "也要核对类型与提议一致。只有实际委托的操作、时刻与对象逐项符合才接受。有疑义只移交。"
                 "以下是待复核的实际操作："
                 + json.dumps(description, ensure_ascii=False)}]
    if prior:
        messages.extend([{"role": "user", "content": prior.original}, time_reply_request(raw, prior)[0][2]])
    messages.append({"role": "user", "content": raw})
    tools = [_function("accept", "逐项符合，可以办理", {}), _function("handoff", "交回处理，保留已有预约", {})]
    verdict, arguments = _call(chat(messages, tools))
    return proposal if verdict == "accept" and not arguments else None
