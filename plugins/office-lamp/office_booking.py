"""Bridge a scored future turn to the employee's configured mentor and MossWork cron."""

import asyncio
import hashlib
import json
import logging
import sqlite3
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import closing
from contextvars import Context
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from threading import Lock, Thread
from time import monotonic
from zoneinfo import ZoneInfo

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage
from langgraph.constants import TAG_NOSTREAM
from openai import APIError

from .booking_plan import PendingTime, booked_scene, booking_time_turn, is_new_request, time_reply_request
from .lamp_review import _database
from .office_scene_plan import catalog, scene_scope_issue


@dataclass
class BookingTurn:
    policy: dict
    raw: str
    message_id: str
    history: list
    time_reply: list | None = None
    room: dict | None = None  # Transient only. Never persist a room or send it to the mentor.
    delegated_revision: str | None = None  # Verified catalog vote followed by a separate future-rule vote.


def pending_reply(history):
    if history and isinstance(history[-1], AIMessage):
        return history[-1].additional_kwargs.get("office_booking_time")


# Distinguish a separately requested device action from a selected booking tool.
INDEPENDENT_REQUEST = object()


def carry_time_question(reply, history):
    question = pending_reply(history)
    if question:
        reply.result[0].additional_kwargs["office_booking_time"] = question
    return reply


def after_room_score(policy, raw, message, history, decision, context):
    action, target = decision["action"], decision["target"]
    turn = BookingTurn(policy, raw, message, history)
    if action == "future_rule" and target in (None, "future_rule"):
        return turn
    waiting = pending_reply(history)
    if not waiting:
        return None
    # A direct read, hold or explanation needs only the current room decision.
    if action in {"read", "read_lux", "read_motion", "list_devices", "help_request", "text_request", "hold"}:
        return None
    if action in {"question", "clarify", "clarify_scene", "unavailable"}:
        return turn
    # The room scorer does not receive the two offered times. Before a potential
    # live write, distinguish a separate request from an answer to that question.
    setting = policy["scene_booking"]
    wait = pending_time(waiting, (policy["actor"], policy["thread"]), catalog(policy)["revision"],
                        ZoneInfo(setting["timezone"]))
    if context is None or context.model_factory is None:
        return render({"text": "暂时无法核实这句是否与原预约有关，本次没有操作设备。"})
    model = context.model_factory.get_chat_model(setting["mentor_model"], max_retries=0)
    messages, schema = time_reply_request(raw, wait)
    calls = mentor_chat(model, messages, schema)
    if is_new_request(calls):
        return INDEPENDENT_REQUEST
    turn.time_reply = calls
    return turn


def state_key(turn):
    return turn.policy["actor"], turn.policy["thread"], turn.message_id


def journal(turn, column, value=None):
    """Keep the winning plan and final reply across retries or a failed DB readback."""
    if column not in ("proposal", "answer"):
        raise ValueError("invalid journal field")
    path = _database()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = state_key(turn)
    digest = hashlib.sha256(turn.raw.encode()).hexdigest()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS office_scene_bookings (
            actor TEXT, thread TEXT, message TEXT, digest TEXT NOT NULL, proposal TEXT, answer TEXT,
            PRIMARY KEY (actor,thread,message))""")
        db.execute(
            "INSERT OR IGNORE INTO office_scene_bookings(actor,thread,message,digest) VALUES (?,?,?,?)",
            (*key, digest),
        )
        if value is not None:
            db.execute(
                f"UPDATE office_scene_bookings SET {column}=? WHERE actor=? AND thread=? AND message=? "
                f"AND digest=? AND {column} IS NULL",
                (json.dumps(value, ensure_ascii=False), *key, digest),
            )
        saved, entry = db.execute(
            f"SELECT digest,{column} FROM office_scene_bookings WHERE actor=? AND thread=? AND message=?", key
        ).fetchone()
        if saved != digest:
            raise ValueError("employee turn changed")
        return json.loads(entry) if entry is not None else None


def render(answer):
    kwargs = {"office_booking_time": answer["pending"]} if "pending" in answer else {}
    return ModelResponse(result=[AIMessage(content=answer["text"], additional_kwargs=kwargs)])


def pending_time(data, owner, revision, zone):
    if not data:
        return None
    if data["owner"] != list(owner) or data["catalog"] != revision or data["zone"] != zone.key:
        raise ValueError("booking conversation or catalog changed")
    return PendingTime(
        owner, data["original"], data["operation"], data["target"], data["snapshot"], tuple(data["times"]), zone
    )


def fixed_scope(room, scenes, jobs, words, waiting, proposal):
    """A scheduler job only retains a scene title. Do not silently discard a device."""
    if not room:
        return False
    if waiting is not None:
        move = waiting.operation == "move_booking"
        target = waiting.target
    else:
        name, args = proposal
        move = name == "cronjob_update"
        target = args["cron_id"] if move else booked_scene(args, scenes)
    if move:
        job, = (row for row in jobs if row["id"] == target)
        target = job["scene_id"]
    scene, = (entry for entry in scenes if entry["id"] == target)
    return not any(scene_scope_issue(scene["name"], raw, room) for raw in words)


def new_booking_scope_issue(turn, directory, jobs, pending):
    """Reject an impossible new fixed-scene booking before asking for a time.

    Both model calls have already seen the original turn. Keep the normal
    scheduling path for an existing job, a follow-up, or an ambiguous target.
    """
    if (not turn.delegated_revision or turn.delegated_revision != directory["revision"]
            or jobs or pending is not None or turn.time_reply is not None or not turn.room
            or len(directory["scenes"]) != 1):
        return None
    title = directory["scenes"][0]["name"]
    if turn.raw.count(title) != 1:
        return None
    return scene_scope_issue(title, turn.raw, turn.room)


def scoped_jobs(rows, session, thread, scenes, now):
    jobs = []
    for row in rows:
        trigger = row.get("trigger", "")
        scene = booked_scene(row, scenes)
        if (
            row.get("session_key") != session
            or row.get("origin_thread_id") != thread
            or not row.get("enabled")
            or row.get("task_type") != "agent"
            or row.get("fresh_thread") is not False
            or not trigger.startswith("date:")
            or scene is None
        ):
            continue
        when = datetime.fromisoformat(trigger[5:])
        if when.utcoffset() is not None and when > now:
            jobs.append(
                {
                    "id": row["id"],
                    "scene_id": scene,
                    "local_time": when.astimezone(now.tzinfo).isoformat(timespec="minutes"),
                }
            )
    return jobs


def mentor_chat(model, messages, schema):
    # The employee UI streams the outer turn. The booking endpoint accepts one
    # complete tool response, even when a streaming callback is inherited.
    reply = model.bind_tools(schema, tool_choice="auto").invoke(
        messages, stream=False, config={"tags": [TAG_NOSTREAM]}
    )
    if reply.invalid_tool_calls:
        return []
    return [
        {"type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
        for c in reply.tool_calls
    ]


# A catalog name can require the identical mentor interpretation on every use.
# Only its interpretation is reusable. Never store a plan, device state or permission.
_NAME_REVIEWS = OrderedDict()
_REVIEW_LOCK = Lock()
_REVIEW_SECONDS = 600
# One optional interpretation at a time, never a field command or a booking.
_PRIMING = {}
_NEXT_PRIME = OrderedDict()


def _review_key(raw, scene, policy):
    if (policy.get("reuse_scene_name_review", True) is not True or not isinstance(raw, str)
            or not raw or raw != scene.get("name") or not policy.get("direct_scene_approvals")):
        return None
    from .office_scene_plan import approved_directly

    visible = catalog(policy)
    matches = [item for item in visible["scenes"] if item == scene]
    if len(matches) != 1:
        return None
    entry, = (item for item in policy["registered_scenes"] if item["id"] == scene["id"])
    approval = {"scene_id": entry["id"], "plan_revision": entry["revision"], "description": entry["description"]}
    if not approved_directly(policy, approval):
        return None
    identity = [policy["actor"], policy["thread"], policy["scene_booking"]["mentor_model"],
                visible["revision"], scene, raw]
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).digest()


def _reviewed(key):
    with _REVIEW_LOCK:
        now = monotonic()
        while _NAME_REVIEWS and next(iter(_NAME_REVIEWS.values())) <= now:
            _NAME_REVIEWS.popitem(last=False)
        return key in _NAME_REVIEWS


def pending_local_review_key(raw, scene, policy):
    """Check whether the normal resolution would need a local name vote."""
    if policy.get("local_scene_name_review", True) is not True:
        return None
    key = _review_key(raw, scene, policy)
    if key is None or _reviewed(key):
        return None
    with _REVIEW_LOCK:
        return None if key in _PRIMING else key


def _remember_review(key):
    with _REVIEW_LOCK:
        _NAME_REVIEWS.pop(key, None)
        _NAME_REVIEWS[key] = monotonic() + _REVIEW_SECONDS
        while len(_NAME_REVIEWS) > 64:
            _NAME_REVIEWS.popitem(last=False)


def _interpret_scene_name(model, raw, scene):
    from .booking_plan import _function

    messages = [
        {"role": "system", "content": "判断这句话是否明确要求现在运行所列场景。查询、讨论、等待、"
         "安排以后执行或取消时保持现场原样。只调用一个工具。\n" + json.dumps(scene, ensure_ascii=False)},
        {"role": "user", "content": raw},
    ]
    calls = mentor_chat(model, messages, [
        _function("start_now", "明确委托现在执行整套场景", {}),
        _function("leave_unchanged", "保留当前设备状态", {}),
    ])
    if len(calls) != 1:
        return False
    call = calls[0]["function"]
    return call["name"] == "start_now" and json.loads(call["arguments"]) == {}


def _prime_name(factory, mentor, scene, key, pending):
    # Only the catalog and model client enter this context. No user text, history,
    # execution callback, approval, gateway credentials or LangGraph configuration.
    result = None
    try:
        model = factory.get_chat_model(mentor, max_retries=0)
        result = _interpret_scene_name(model, scene["name"], scene)
        if result:
            _remember_review(key)
    except Exception:
        logging.getLogger(__name__).info("Scene name preflight unavailable")
    finally:
        with _REVIEW_LOCK:
            _PRIMING.pop(key, None)
        pending.set_result(result)


def prepare_scene_name(context, policy):
    """After an interactive read, interpret the sole approved title off the request path."""
    if (context is None or not policy.get("scene_booking") or not policy.get("direct_scene_approvals")
            or policy.get("prime_scene_name_review", True) is not True):
        return False
    try:
        factory = context.model_factory
        if factory is None:
            return False
        scenes = catalog(policy)["scenes"]
        if len(scenes) != 1:
            return False
        scene = scenes[0]
        key = _review_key(scene["name"], scene, policy)
        if key is None or _reviewed(key):
            return False
        mentor = policy["scene_booking"]["mentor_model"]
        pending = Future()
        worker = Thread(target=Context().run, args=(_prime_name, factory, mentor, scene, key, pending),
                        name="office-scene-name", daemon=True)
        with _REVIEW_LOCK:
            now = monotonic()
            if _PRIMING or _NEXT_PRIME.get(key, 0) > now or _NAME_REVIEWS.get(key, 0) > now:
                return False
            _NEXT_PRIME.pop(key, None)
            _NEXT_PRIME[key] = now + _REVIEW_SECONDS
            if len(_NEXT_PRIME) > 64:
                _NEXT_PRIME.popitem(last=False)
            _PRIMING[key] = pending
            try:
                worker.start()
            except RuntimeError:
                _PRIMING.pop(key, None)
                raise
        return True
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return False


def confirm_scene_now(raw, scene, context, policy, *, local_review=None):
    """Resolve a disagreement between the scene selection and a hold vote."""
    if context is None or context.model_factory is None:
        return False
    key = _review_key(raw, scene, policy)
    if key is not None:
        with _REVIEW_LOCK:
            pending = _PRIMING.get(key)
        if _reviewed(key):
            return True
        if pending is not None:
            try:
                reviewed = pending.result(timeout=12)
            except TimeoutError:
                return False
            if reviewed is not None:
                return reviewed and _review_key(raw, scene, policy) == key and _reviewed(key)
        if local_review is not None and policy.get("local_scene_name_review", True) is True:
            # An inconclusive local answer cannot turn into an operation by retrying
            # the mentor. Only a provider lacking this protocol returns None.
            local = local_review()
            if local is not None:
                return local is True and _review_key(raw, scene, policy) == key
    model = context.model_factory.get_chat_model(policy["scene_booking"]["mentor_model"], max_retries=0)
    confirmed = _interpret_scene_name(model, raw, scene)
    if confirmed and key is not None and _review_key(raw, scene, policy) == key:
        _remember_review(key)
    return confirmed


async def handle(turn, request, context, run_config):
    try:
        return await _handle(turn, request, context, run_config)
    except (
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        OSError,
        sqlite3.Error,
        ImportError,
        APIError,
    ) as exc:
        logging.getLogger(__name__).warning("Unable to verify scene booking (%s)", type(exc).__name__)
        return render({"text": "暂时无法核实这笔预约。请在此对话的定时任务列表核对结果。"})


async def _handle(turn, request, context, run_config):
    owner = state_key(turn)[:2]
    cfg = run_config.get("configurable") or {}
    if (
        not cfg.get("agent_id")
        or not cfg.get("session_key")
        or (str(cfg.get("user")), cfg.get("thread_id")) != owner
    ):
        raise ValueError("missing authenticated booking context")
    answer = journal(turn, "answer")
    if answer is not None and "job_id" not in answer:
        return render(answer)
    setting = turn.policy["scene_booking"]
    zone = ZoneInfo(setting["timezone"])
    now = datetime.now(zone)
    directory = catalog(turn.policy)
    scenes = directory["scenes"]
    revision = directory["revision"]
    session = cfg["session_key"]
    tools = {tool.name: tool for tool in request.tools if hasattr(tool, "ainvoke")}
    # Older native tools do not persist creation receipts. Do not replay a creation through them.
    from octop.infra.cron.manager import CronCreateSpec

    if not {"request_key", "origin_thread_id"} <= CronCreateSpec.__dataclass_fields__.keys():
        raise RuntimeError("scheduler lacks thread-bound booking receipts")
    key = hashlib.sha256(json.dumps(state_key(turn), ensure_ascii=False).encode()).hexdigest()
    tool_config = {
        **run_config,
        "configurable": {**cfg, "cron_creation_request_key": key, "cron_origin_thread_id": owner[1]},
    }

    async def call(name, args, *, expected=None):
        config = tool_config
        if expected is not None:
            config = {
                **tool_config,
                "configurable": {**tool_config["configurable"], "cron_expected_scene": expected},
            }
        result = json.loads(await tools[name].ainvoke(args, config=config))
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError("native scheduler rejected request")
        return result

    if answer is not None:
        rows = await call("cronjob_list", {})
        active = scoped_jobs(rows, session, owner[1], scenes, now)
        current = next((job for job in active if job["id"] == answer["job_id"]), None)
        if current is None:
            return render({"text": "原预约已处理，当前任务列表中没有这笔待执行的预约。"})
        if current["local_time"] != answer["local_time"] or current["scene_id"] != answer["scene_id"]:
            return render({"text": "原预约已发生变更，请在此对话的定时任务列表查看当前安排。"})
        return render(answer)

    record = journal(turn, "proposal")
    if record is None:
        pending = pending_time(pending_reply(turn.history), owner, revision, zone)
        jobs = scoped_jobs(await call("cronjob_list", {}), session, owner[1], scenes, now)
        issue = new_booking_scope_issue(turn, directory, jobs, pending)
        if issue:
            record = journal(turn, "proposal", {"answer": {"text": issue + "本次没有新增预约。"}})
    if record is None:
        if context is None or context.model_factory is None:
            raise RuntimeError("mentor factory unavailable")
        model = await asyncio.to_thread(context.model_factory.get_chat_model, setting["mentor_model"], max_retries=0)

        def chat(messages, schema):
            return mentor_chat(model, messages, schema)

        outcome, wait, proposal = await asyncio.to_thread(
            booking_time_turn, turn.raw, owner, now, scenes, jobs, chat, pending=pending, reply_calls=turn.time_reply,
            parallel_review=setting.get("parallel_new_booking_review", True),
            check_scope=partial(fixed_scope, turn.room, scenes, jobs),
        )
        if outcome == "scope_conflict":
            text = ("预约只能运行原来的整套场景，无法同时排除或另调指定设备。本次没有新增或修改预约。"
                    if turn.room else "暂时无法核对场景涉及的设备。本次没有新增或修改预约。")
            record = {"answer": {"text": text}}
        elif wait is not None:
            data = dict(
                owner=list(owner),
                catalog=revision,
                zone=zone.key,
                original=wait.original,
                operation=wait.operation,
                target=wait.target,
                times=list(wait.times),
                snapshot=wait.snapshot,
            )
            options = [datetime.fromisoformat(v).strftime("%m-%d %H:%M") for v in wait.times]
            record = {"answer": {"text": f"你指的是当地时间 {options[0]} 还是 {options[1]}？", "pending": data}}
        elif outcome == "propose" and proposal:
            name, args = proposal
            expected = next((j for j in jobs if j["id"] == args.get("cron_id")), None)
            record = {"name": name, "args": args, "expected": expected, "session": session,
                      "catalog": revision, "scope_checked": True}
        else:
            record = {"answer": {"text": "本次没有安排或修改场景预约。"}}
        record = journal(turn, "proposal", record)
    if "answer" in record:
        return render(journal(turn, "answer", record["answer"]))
    # A pre-upgrade proposal without an answer may already have run. Never
    # resubmit it without a scope check or claim that no job was created.
    if record.get("scope_checked") is not True or record["session"] != session or record["catalog"] != revision:
        raise ValueError("booking registration changed")
    name, args = record["name"], record["args"]
    when = datetime.fromisoformat(args["trigger"][5:])
    if name == "cronjob_create":
        if when <= datetime.now(zone):
            raise ValueError("booking time passed")
        created = await call(name, args)
        ident = created["id"]
    elif name == "cronjob_update":
        ident = args["cron_id"]
        row = await call("cronjob_get", {"cron_id": ident})
        matching = scoped_jobs([row], session, owner[1], scenes, datetime.now(zone))
        if not matching or matching[0]["scene_id"] != record["expected"]["scene_id"]:
            raise ValueError("the intended booking changed")
        if row["trigger"] != args["trigger"]:
            if matching[0] != record["expected"] or when <= datetime.now(zone):
                raise ValueError("booking time changed")
            await call(name, args, expected=(owner[1], row["trigger"], row["prompt"]))
    else:
        raise ValueError("unsupported booking proposal")
    saved = await call("cronjob_get", {"cron_id": ident})
    scene_id = booked_scene(saved, scenes)
    if (
        saved.get("origin_thread_id") != owner[1]
        or saved["session_key"] != session
        or not saved["enabled"]
        or saved["task_type"] != "agent"
        or saved["fresh_thread"] is not False
        or scene_id is None
        or (name == "cronjob_update" and scene_id != record["expected"]["scene_id"])
        or any(saved.get(k) != v for k, v in args.items() if k != "cron_id")
    ):
        raise ValueError("booking readback differs from proposal")
    local = when.astimezone(zone).strftime("%Y-%m-%d %H:%M")
    verb = "已预约" if name == "cronjob_create" else "已改期"
    return render(
        journal(
            turn,
            "answer",
            {
                "job_id": ident,
                "local_time": when.astimezone(zone).isoformat(timespec="minutes"),
                "scene_id": scene_id,
                "text": f"{verb}「{saved['name']}」于 {local}（{zone.key}）执行一次。任务编号 {ident}。",
            },
        )
    )
