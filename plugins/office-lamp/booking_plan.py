"""Bind a mentor decision to the office catalog and a future local time."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from dataclasses import dataclass
from datetime import datetime, tzinfo
from threading import BoundedSemaphore

from .booking_dates import (
    _consistent_times,
    calendar_matches,
    dated_times,
    future_instant,
    reply_clock_evidence,
)


def scene_catalog(scenes):
    if not isinstance(scenes, list):
        raise ValueError("expected a registered scene list")
    catalog = {}
    names = set()
    for scene in scenes:
        if not isinstance(scene, dict) or set(scene) != {"id", "name", "description"}:
            raise ValueError("expected only registered scene metadata")
        scene_id, name, description = (scene[key] for key in ("id", "name", "description"))
        if not all(
            isinstance(v, str) and v and v.strip() == v and v.isprintable()
            for v in (scene_id, name, description)
        ):
            raise ValueError("incomplete registered scene")
        if scene_id in catalog or name.strip() in names:
            raise ValueError("duplicate registered scene")
        names.add(name.strip())
        catalog[scene_id] = (name, description)
    return catalog


def _function(name, description, fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True)
class PendingTime:
    owner: tuple[str, str]
    original: str
    operation: str
    target: str
    snapshot: str
    times: tuple[str, str]
    zone: tzinfo


def _snapshot(record):
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _targets(scenes, bookings):
    catalog = scene_catalog(scenes)
    targets = {}
    for s in scenes:
        targets[("create_booking", s["id"])] = (_snapshot(s), f"新增一笔「{s['name']}」预约，保留已有任务")
    for job in bookings:
        scene = catalog.get(job["scene_id"])
        key = ("move_booking", job["id"])
        if key in targets or not scene:
            raise ValueError("invalid conversation booking directory")
        targets[key] = (_snapshot([job, scene]), f"改动原定 {job['local_time']} 的「{scene[0]}」预约")
    return targets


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


def time_reply_request(raw, pending):
    a, b = pending.times
    messages = [
        {
            "role": "system",
            "content": "员工在给一笔已绑定的预约补时间。只根据新答复判断。明确选定给出的某一时刻就调用 select_time。"
            "答复犹豫选 clarify。员工明确提出另一条可独立处理的新请求时选 new_request。咨询这两个选项、暂停或撤回选 handoff。禁止替员工改动原业务。",
        },
        {"role": "user", "content": pending.original},
        {"role": "assistant", "content": f"你指的是第一个时刻 {a}，还是第二个时刻 {b}？"},
        {"role": "user", "content": raw},
    ]
    tools = [
        _function(
            "select_time", "选择问句里的一个时刻，继续原预约", {"position": {"type": "integer", "enum": [1, 2]}}
        ),
        _function("clarify", "继续等待明确时刻", {}),
        _function("new_request", "这是一条清楚的新指令，独立于原预约", {}),
        _function("handoff", "保留原状", {}),
    ]
    return messages, tools


def is_new_request(calls):
    return _call(calls) == ("new_request", {})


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
    return "propose", dated_proposal(pending.operation, pending.target, clock, scenes, bookings, local_now)


def scene_prompt(name):
    # Cron sends this as a new ordinary turn. The scorer can interpret a
    # quoted title as a reference requiring clarification at delivery time.
    return f"执行{name}"


def booked_scene(row, scenes):
    """Match the exact saved title and prompt, including pre-0.9.17 jobs."""
    for scene in scenes:
        name = scene["name"]
        if row.get("name") == name[:80] and row.get("prompt") in (
            scene_prompt(name), f"现在运行已登记的「{name}」场景。"
        ):
            return scene["id"]
    return None


def dated_proposal(operation, target, clock, scenes, bookings, now):
    instant = future_instant(datetime.fromisoformat(clock), now)
    if instant is None:
        raise ValueError("missing future instant")
    trigger = "date:" + instant.isoformat()
    if operation == "move_booking" and any(row["id"] == target for row in bookings):
        return "cronjob_update", {"cron_id": target, "trigger": trigger}
    if operation != "create_booking" or target not in scene_catalog(scenes):
        raise ValueError("no matching registered scene")
    name = scene_catalog(scenes)[target][0]
    return "cronjob_create", {
        "name": name[:80],
        "trigger": trigger,
        "prompt": scene_prompt(name),
        "task_type": "agent",
        "fresh_thread": False,
    }


def _passive_tools():
    """These readings describe words, never an instruction to schedule equipment."""
    return [
        _function("reported_speech", "员工只是在复述别人的原话、计划或建议，没有另行委托我办理", {}),
        _function("example_only", "员工给出例句、假设、样例或演示内容，句内的命令仅用于说明", {}),
    ]


def scope_request(raw, scenes, now):
    choices = list(scene_catalog(scenes))
    field = {"type": "string", "enum": choices}
    context = {"当地时刻": now.isoformat(timespec="minutes"), "已有场景": scenes}
    messages = [
        {
            "role": "system",
            "content": "只判断当前说话人本人是否委托本系统在未来运行一次已有场景。先判断整句话在做什么。"
            "说话人转述别人的安排选 reported_speech，举例或假设选 example_only。"
            "被引用的命令即使带有时间、请托或自动执行要求，也只属于引用内容。"
            "只有说话人另行明确要求你照办，才考虑办理。"
            "只能原样运行整个场景。要求跳过、保留或额外操作设备时选 handoff。"
            "若要求把话带给另一个人或提醒别人操作，"
            "员工委托的是传话。即使消息里有完整的场景和时间，也只能选 message_only。"
            "直接委托本系统在未来运行一次场景，应新增独立的执行；只有用户明确指向要被替换的旧预约，才可改动那一笔。"
            "一个已登记场景是可复用的配置，场景名本身不能指认有一笔旧预约要改。"
            "如果要改期，请摘录用户原话里指向那笔原预约的文字。询问方法、代写、取消或其他请求交回完整对话。"
            "用户提供了具体场景和时刻，也可能只是希望你教他怎么操作。"
            "例如「怎样预订明早八点的迎宾？」要说明步骤；「帮我预订明早八点的迎宾」才是委托办理。"
            "只调用一个工具。\n" + json.dumps(context, ensure_ascii=False),
        },
        {"role": "user", "content": raw},
    ]
    return messages, [
        *_passive_tools(),
        _function("message_only", "用户请人传话或提醒他人操作。仅识别用途，不发消息，不改预约", {}),
        _function("add_run", "用户委托本系统到点自动运行一次已登记场景", {"scene_id": field}),
        _function(
            "replace_run",
            "变更原已预订的一次执行",
            {
                "scene_id": field,
                "booking_reference": {
                    "type": "string",
                    "description": "逐字摘录原话中说明要更改一笔已有预约的短语",
                },
            },
        ),
        _function("explain_how", "回答如何预约或改期的问题，向员工说明方法", {}),
        _function("handoff", "保留已有预约，由其他能力处理", {}),
    ]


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
    messages = [
        {
            "role": "system",
            "content": "只认领用户明确指认的一笔原预约。对象不唯一应移交。\n"
            + json.dumps(choices, ensure_ascii=False),
        },
        {"role": "user", "content": raw},
    ]
    tools = [
        _function(
            "identify", "指明原预约", {"booking_id": {"type": "string", "enum": [j["id"] for j in choices]}}
        ),
        _function("handoff", "无法唯一认领", {}),
    ]
    chosen, values = _call(chat(messages, tools))
    if (
        chosen == "identify"
        and set(values) == {"booking_id"}
        and any(values["booking_id"] == j["id"] for j in choices)
    ):
        return "move_booking", values["booking_id"]
    return None


def _scope_booking(raw, owner, now, scenes, bookings, chat, times, *, move_only=False):
    messages, tools = scope_request(raw, scenes, now)
    scope = scope_target(chat(messages, tools), raw, scenes, bookings, chat)
    if scope is None:
        return "handoff", None, None
    op, target = scope
    if move_only and op != "move_booking":
        return "handoff", None, None
    if len(times) == 2:
        snapshot, _ = _targets(scenes, bookings)[op, target]
        return "clarify", PendingTime(tuple(owner), raw, op, target, snapshot, times, now.tzinfo), None
    return "propose", None, dated_proposal(op, target, times[0], scenes, bookings, now)


def review_new_run(raw, now, scenes, chat):
    """Read the original commission independently, without showing the proposed change."""
    catalog = scene_catalog(scenes)
    quotes = [item["text"] for item in calendar_matches(raw, now)]
    if not quotes:
        return None
    context = {"当地参考时刻": now.isoformat(timespec="minutes"), "已有场景": scenes}
    messages = [
        {"role": "system", "content": "辨认原话中是谁给谁下指令。原话只是在讲他人的安排选 reported_speech，"
         "只是在举例、假设或展示说法选 example_only。引文内的请求不能代表用户本人的委托。"
         "员工本人确实让本系统在将来执行已登记场景一次，"
         "请选择 schedule_once，独立识别场景，并逐字摘录员工说的日期和时间。由日历换算这个时刻。"
         "预约必须完整执行原场景。若排除或附加设备、改动场景内容，请选 other。"
         "区分要求你安排设备动作与要求你通知某人。把动作和时间告诉别人就已完成的任务，"
         "以及咨询或写作，请选 answer_in_words。时间和动作可以只是消息的内容。"
         "改动或取消旧预约、没有委托、时间或对象不清楚，请选 other。"
         "工具只记录你的判断。\n" + json.dumps(context, ensure_ascii=False)},
        {"role": "user", "content": raw},
    ]
    # The examples distinguish asking someone to act from asking for words about acting.
    # They use a separate fixture clock and scene. The actual request stays in its original role.
    examples = [
        ("前台说周一上午九点开迎宾。", "reported_speech"),
        ("打个比方，周一上午九点替我开迎宾。", "example_only"),
        ("前台说过这个安排，请你替我订好周一上午九点的迎宾。", "schedule_once"),
        ("请把后天下午两点的迎宾运行安排好。", "schedule_once"),
        ("请教我如何把后天下午两点的迎宾运行安排好。", "answer_in_words"),
        ("替我拟个通知，告诉大家后天下午两点运行迎宾。", "answer_in_words"),
        ("请提醒前台后天下午两点开迎宾。", "answer_in_words"),
        ("请让系统在后天下午两点自动开迎宾。", "schedule_once"),
    ]
    messages[0]["content"] += "\n以下对照只展示原话要求交付的结果，例句里的场景、时刻不参与本次预约：" + json.dumps(examples, ensure_ascii=False)
    fields = {
        "scene_id": {"type": "string", "enum": list(catalog)},
        "time_quote": {"type": "string", "enum": quotes, "description": "从员工原话完整引用日期和时刻，包括二者之间的时区。"},
    }
    tools = [*_passive_tools(), _function("schedule_once", "替员工安排一次将来的执行", fields),
             _function("answer_in_words", "传话、通知他人、回答问题、写文字或说明方法", {}),
             _function("other", "没有明确委托新增一次执行", {})]
    verdict, args = _call(chat(messages, tools))
    scene = args.get("scene_id")
    if (verdict != "schedule_once" or set(args) != {"scene_id", "time_quote"}
            or not isinstance(scene, str) or scene not in catalog):
        return None
    quote = args["time_quote"]
    if not isinstance(quote, str) or quote not in quotes:
        return None
    times = dated_times(quote, now)
    return (catalog[scene][0], times[0]) if len(times) == 1 else None


def review_move_reply(raw, prior, scenes, bookings, chat):
    """Reconstruct the amended booking from the conversation, without showing the first decision."""
    catalog = scene_catalog(scenes)
    choices = {
        job["id"]: {"场景": catalog[job["scene_id"]][0], "原定时间": job["local_time"]}
        for job in bookings if job["scene_id"] in catalog
    }
    if prior.target not in choices:
        return None
    # A later answer about AM/PM can complete either an instruction or a draft.
    # Read the original commission in isolation before using that answer.
    purpose = [
        {"role": "system", "content": "员工交给你的第一项工作是什么？请按最终交付物只选一个工具。"
         "例如，替我编辑一段关于调课的消息，交付物是文字；请把已订的课换一天，交付物是修改后的预约。"
         "原句里面转述的命令是代写内容时，按整句要求选文字。"},
        {"role": "user", "content": prior.original},
    ]
    tools = [
        _function("change_existing_booking", "实际变更一笔已有预约", {}),
        _function("supply_words", "答疑、举例、写作或转述", {}),
        _function("other", "其他用途或要求不明确", {}),
    ]
    if _call(chat(purpose, tools)) != ("change_existing_booking", {}):
        return None
    messages = time_reply_request(raw, prior)[0]
    messages[0] = {
        "role": "system",
        "content": "分别判断两句话。先从第一句话判断员工要你交付的是预约变更，还是一段文字。"
        "请你改动预约、再回答早晚，是在办理改期。请你写邮件或解释如何改动、再提供时间，是在完善文字。"
        "即使两句拼起来包含完整场景和时间，写作或咨询也只调用 answer_in_words。"
        "确实委托改期才独立选出原预约和员工选定的当地时刻。若员工撤回、另有要求或没有选定，交回对话。"
        "可用的原预约如下。\n" + json.dumps(choices, ensure_ascii=False),
    }
    tools = [
        _function("reschedule", "员工委托将已有预约改到选定时刻", {
            "booking_id": {"type": "string", "enum": list(choices)},
            "local_time": {"type": "string", "enum": list(prior.times)},
        }),
        _function("answer_in_words", "员工索要的是文字、举例或解释", {}),
        _function("handoff", "没有唯一明确的改期委托", {}),
    ]
    name, fields = _call(chat(messages, tools))
    if name == "reschedule" and set(fields) == {"booking_id", "local_time"}:
        return fields["booking_id"], fields["local_time"]
    return None


def _checked_creation(proposal, reviewed, now):
    if reviewed is None:
        return None
    _, args = proposal
    when = datetime.fromisoformat(args["trigger"].removeprefix("date:")).astimezone(now.tzinfo)
    scene_name, local_time = reviewed
    if scene_prompt(scene_name) != args["prompt"] or scene_name[:80] != args["name"]:
        return None
    return proposal if local_time == when.replace(tzinfo=None).isoformat(timespec="minutes") else None


def review_time_proposal(raw, prior, proposal, now, scenes, bookings, chat):
    """Independently verify an already formed proposal. Review cannot introduce a write."""
    if proposal is None:
        return None
    name, args = proposal
    if name not in {"cronjob_create", "cronjob_update"}:
        raise ValueError("expected one dated booking proposal")
    if name == "cronjob_update" and prior is not None:
        when = datetime.fromisoformat(args["trigger"].removeprefix("date:")).astimezone(prior.zone)
        local = when.replace(tzinfo=None).isoformat(timespec="minutes")
        if prior.operation != "move_booking" or prior.target != args["cron_id"] or local not in prior.times:
            return None
        reviewed = review_move_reply(raw, prior, scenes, bookings, chat)
        return proposal if reviewed == (prior.target, local) else None
    if name == "cronjob_create" and prior is None:
        return _checked_creation(proposal, review_new_run(raw, now, scenes, chat), now)
    description = {
        "办理": "新增一笔、保留原预约" if name == "cronjob_create" else "变更一笔旧预约",
        "当地时间": datetime.fromisoformat(args["trigger"].removeprefix("date:"))
        .astimezone(now.tzinfo)
        .isoformat(),
        "对象": args.get("name", args.get("cron_id")),
    }
    description["当地参考时刻"] = now.isoformat(timespec="minutes")
    if name == "cronjob_update":
        matching = [job for job in bookings if job["id"] == args["cron_id"]]
        if len(matching) != 1:
            return None
        job = matching[0]
        description["对象"] = {
            "预约": job["id"],
            "场景": next(s["name"] for s in scenes if s["id"] == job["scene_id"]),
            "原定时间": job["local_time"],
        }
    messages = [
        {
            "role": "system",
            "content": "独立核对员工现在是否委托了这次数据库变更。"
            "要求向他人传话、提醒别人去做、转述别人的话都应移交。补充消息中的时刻也不能据此办理。"
            "先理解整句是咨询、举例、要求文字，还是现在委托办理。若员工在最新答复中改为新增或改动，"
            "也要核对类型与提议一致。只有实际委托的操作、时刻与对象逐项符合才接受。有疑义只移交。"
            "以下是待复核的实际操作：" + json.dumps(description, ensure_ascii=False),
        }
    ]
    if prior:
        messages.extend([{"role": "user", "content": prior.original}, time_reply_request(raw, prior)[0][2]])
    messages.append({"role": "user", "content": raw})
    tools = [_function("accept", "逐项符合，可以办理", {}), _function("handoff", "交回处理，保留已有预约", {})]
    verdict, arguments = _call(chat(messages, tools))
    return proposal if verdict == "accept" and not arguments else None


# One extra read-only interpretation per process. Concurrent turns retain the
# serial path rather than queueing behind another employee's request.
_REVIEW_SLOT = BoundedSemaphore(1)


def _parallel_create(raw, owner, now, scenes, chat, times):
    # Both model calls see the original commission, not one another's result.
    # The worker has no scheduler tools or inherited LangGraph callbacks.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-date") as pool:
        second = pool.submit(Context().run, review_new_run, raw, now, scenes, chat)
        outcome, _, proposal = _scope_booking(raw, owner, now, scenes, [], chat, times)
        if outcome != "propose" or not proposal or proposal[0] != "cronjob_create":
            return "handoff", None, None
        checked = _checked_creation(proposal, second.result(), now)
        if checked is None:
            return "handoff", None, None
        return "propose", None, checked


def booking_time_turn(raw, owner, now, scenes, bookings, chat, *, pending=None, reply_calls=None,
                      parallel_review=False, check_scope=None):
    """Handle a routed future request or its next reply; chat returns actual tool_calls.

    The host keeps pending only for this employee/thread. A handoff carries the
    current user turn into ordinary handling. Only a proposal may enter native cron.
    """
    def checked(outcome, waiting, proposal):
        if check_scope is not None and (waiting is not None or proposal is not None):
            words = (raw,) if pending is None else (pending.original, raw)
            if not check_scope(words, waiting, proposal):
                return "scope_conflict", None, None
        return outcome, waiting, proposal

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("missing employee message")
    if pending is None:
        if len(owner) != 2 or not all(isinstance(x, str) and x.strip() for x in owner):
            raise ValueError("missing conversation owner")
        times = dated_times(raw, now)
        # A reference to when the employee made the booking (e.g. 刚才) can
        # coexist with a new time. Never use the relaxed parse to create a job.
        move_only = not times and len(bookings) == 1
        if move_only:
            times = dated_times(raw, now, move_context=True)
        if not times:
            return "handoff", None, None
        if parallel_review is True and len(times) == 1 and not bookings and _REVIEW_SLOT.acquire(blocking=False):
            try:
                return checked(*_parallel_create(raw, owner, now, scenes, chat, times))
            finally:
                _REVIEW_SLOT.release()
        outcome, waiting, proposal = _scope_booking(raw, owner, now, scenes, bookings, chat, times, move_only=move_only)
    else:
        error = _state_error(pending, owner, now, scenes, bookings)
        if error:
            return error, None, None
        messages, tools = time_reply_request(raw, pending)
        calls = chat(messages, tools) if reply_calls is None else reply_calls
        if is_new_request(calls):
            # A different future commission must be interpreted from the new words alone.
            return booking_time_turn(raw, owner, now, scenes, bookings, chat, check_scope=check_scope)
        outcome, proposal = finish_reply(calls, raw, pending, owner, now, scenes, bookings)
        waiting = pending if outcome == "clarify" else None
    if proposal is not None:
        proposal = review_time_proposal(raw, pending, proposal, now, scenes, bookings, chat)
        if proposal is None:
            return "handoff", None, None
    return checked(outcome, waiting, proposal)
