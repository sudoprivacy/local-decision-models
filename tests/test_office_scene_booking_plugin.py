"""Scheduled scene requests through the employee middleware with native MossWork jobs."""

import asyncio
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("moss_harness")
pytest.importorskip("recognizers_date_time")
from langchain_core.messages import AIMessage, HumanMessage
from octop.config import MossworkConfig
from octop.infra.cron.delivery import CronDeliveryService, command_from_row
from octop.infra.cron.manager import CronCreateSpec, CronManager
from octop.infra.cron.tools import build_cronjob_tools
from octop.infra.db.migrate import run_migrations
from octop.infra.db.pool import SqlitePool
from octop.infra.db.services import build_shared_services
from octop.infra.errors import MossworkError
from octop.infra.gateway.threads import ThreadRegistry
from octop.infra.utils.paths import PathLayout
from octop.infra.utils.ulid import new_ulid


@pytest.mark.parametrize("quote", [
    "今天十六点零五分", "今天十六点〇五分", "今天十六时零五分", "今天十六点零五", "今天16点05分",
    "今天北京时间十六点零五分",
])
def test_padded_minute_is_kept_in_both_proposal_and_independent_quote(plugin, quote):
    from importlib import import_module
    dates = import_module(f"{plugin.__name__}.booking_dates")
    plan = import_module(f"{plugin.__name__}.booking_plan")
    scene = {"id": "end", "name": "闭馆", "description": "闭馆设置"}
    now = datetime(2030, 3, 5, 16, 1, tzinfo=ZoneInfo("Asia/Shanghai"))
    raw = f"请在{quote}运行闭馆"
    assert dates.dated_times(raw, now) == ("2030-03-05T16:05",)

    def choose(messages, tools):
        assert messages[-1]["content"] == raw
        choice = next(t["function"] for t in tools if t["function"]["name"] == "schedule_once")
        assert choice["parameters"]["properties"]["time_quote"]["enum"] == [quote]
        return [{"type": "function", "function": {"name": "schedule_once", "arguments": json.dumps(
            {"scene_id": "end", "time_quote": quote})}}]

    assert plan.review_new_run(raw, now, [scene], choose) == ("闭馆", "2030-03-05T16:05")
    assert not dates.dated_times(raw, now.replace(minute=5))


@pytest.mark.parametrize("raw, quote, expected", [
    ("明天晚上六点再运行闭馆，现在先不要动", "明天晚上六点", "2030-03-06T18:00"),
    ("现在别执行，明早六点零五分再帮我运行闭馆", "明早六点零五分", "2030-03-06T06:05"),
    ("现在别执行，明天晚上六点也不要运行闭馆", "明天晚上六点", None),
])
def test_present_reference_is_context_for_both_reviews(plugin, raw, quote, expected):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 3, 5, 23, 59, 59, tzinfo=ZoneInfo("Asia/Shanghai"))
    scenes = [{"id": "end", "name": "闭馆", "description": "闭馆设置"}]
    seen = []

    def chat(messages, tools):
        assert messages[-1] == {"role": "user", "content": raw}
        shapes = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
        if not seen:
            name, args = "add_run", {"scene_id": "end"}
        else:
            assert shapes["schedule_once"]["properties"]["time_quote"]["enum"] == [quote]
            name, args = ("schedule_once", {"scene_id": "end", "time_quote": quote}) if expected else ("other", {})
        assert name in shapes
        seen.append(name)
        return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]

    outcome, waiting, proposal = plan.booking_time_turn(raw, ("staff", "thread"), now, scenes, [], chat)
    assert len(seen) == 2 and waiting is None
    if expected is None:
        assert outcome == "handoff" and proposal is None
    else:
        assert outcome == "propose" and proposal[0] == "cronjob_create"
        instant = datetime.fromisoformat(proposal[1]["trigger"].removeprefix("date:"))
        assert instant.astimezone(now.tzinfo).replace(tzinfo=None).isoformat(timespec="minutes") == expected


@pytest.mark.parametrize("raw", [
    "现在就运行闭馆",
    "现在不动，明早六点或后天晚上六点运行闭馆",
    "现在不动，明早六点或者下午三点运行闭馆",
    "今天18:00和明天早上六点都运行闭馆",
    "现在不动，明早六点七十分运行闭馆",
])
def test_present_reference_does_not_resolve_multiple_or_invalid_clocks(plugin, raw):
    from importlib import import_module

    dates = import_module(f"{plugin.__name__}.booking_dates")
    now = datetime(2030, 3, 5, 18, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    assert not dates.dated_times(raw, now)


@pytest.mark.parametrize("clock", [
    "十六点零 五分", "十六点70分", "十六点005分", "十六点二三分", "十六点六十分", "16:70", "十六点零五分五秒",
])
def test_incomplete_or_unsupported_clock_does_not_become_an_earlier_booking(plugin, clock):
    from importlib import import_module
    dates = import_module(f"{plugin.__name__}.booking_dates")
    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 3, 5, 10, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    raw = f"明天{clock}运行闭馆"
    assert not dates.dated_times(raw, now)
    assert plan.review_new_run(raw, now, [{"id": "x", "name": "闭馆", "description": "闭馆设置"}], Mock(
        return_value=[])) is None
    assert not dates._consistent_times(["2030-03-06T16:00"], dates.reply_clock_evidence(raw, now))


def test_padded_minutes_preserve_am_pm_ambiguity_and_followup(plugin):
    from importlib import import_module
    dates = import_module(f"{plugin.__name__}.booking_dates")
    now = datetime(2030, 3, 5, 10, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    times = dates.dated_times("明天七点零五分运行闭馆", now)
    assert times == ("2030-03-06T07:05", "2030-03-06T19:05")
    assert dates._consistent_times(times, dates.reply_clock_evidence("晚上七点零五分", now)) == [times[1]]
    assert not dates._consistent_times(times, dates.reply_clock_evidence("晚上七点整", now))


@pytest.mark.parametrize("minute,n", [("三十", "30"), ("三十五", "35"), ("三十九", "39"), ("五十九", "59")])
def test_minutes_never_become_a_day_of_month(plugin, minute, n):
    from importlib import import_module
    dates = import_module(f"{plugin.__name__}.booking_dates")
    now = datetime(2026, 12, 17, 10, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    quote = f"明早七点{minute}分"
    raw = f"请在{quote}运行闭馆"
    assert dates.dated_times(raw, now) == (f"2026-12-18T07:{n}",)
    assert dates.calendar_matches(raw, now)[0]["text"] == quote
    assert dates.reply_clock_evidence(raw, now) == [("datetime", [f"2026-12-18 07:{n}:00"])]


def test_multiple_clocks_keep_original_boundaries_without_picking_one(plugin):
    from importlib import import_module
    dates = import_module(f"{plugin.__name__}.booking_dates")
    now = datetime(2026, 12, 17, 10, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    quotes = ["明早七点三十五分", "后天下午四点零五分"]
    raw = f"我说的是{quotes[0]}还是{quotes[1]}运行闭馆？"
    assert [m["text"] for m in dates.calendar_matches(raw, now)] == quotes
    assert not dates.dated_times(raw, now)


def test_explicit_office_zone_between_day_and_time(plugin):
    from importlib import import_module
    dates = import_module(f"{plugin.__name__}.booking_dates")
    now = datetime(2030, 3, 5, 14, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    assert dates.dated_times("今天北京时间14点22分运行闭馆", now) == ("2030-03-05T14:22",)
    assert not dates.dated_times("今天北京时间14点02分运行闭馆", now)


@pytest.mark.parametrize("initial", ["message_only", "add_run"])
def test_relay_is_not_a_schedule_even_with_a_complete_date(plugin, initial):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 3, 5, 14, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    scenes = [{"id": "open", "name": "开馆", "description": "开放阅览室"}]
    raw = "请转达给管理员，明天上午九点运行开馆。"
    calls = []

    def chat(messages, tools):
        assert messages[-1] == {"role": "user", "content": raw}
        options = {tool["function"]["name"] for tool in tools}
        assert not any(name.startswith("cronjob_") for name in options)
        if not calls:
            assert {"message_only", "add_run", "replace_run"} <= options
            choice = initial
        else:
            assert {"answer_in_words", "schedule_once"} <= options
            choice = "answer_in_words"
        calls.append(choice)
        args = {"scene_id": "open"} if choice == "add_run" else {}
        return [{"type": "function", "function": {"name": choice, "arguments": json.dumps(args)}}]

    result = plan.booking_time_turn(raw, ("staff", "thread"), now, scenes, [], chat)
    assert result == ("handoff", None, None)
    assert calls == (["message_only"] if initial == "message_only" else ["add_run", "answer_in_words"])


@pytest.mark.parametrize("raw,passive", [
    ("同事刚说后天中午十二点运行开馆。", "reported_speech"),
    ("打个比方，后天中午十二点帮我启动开馆。", "example_only"),
])
@pytest.mark.parametrize("first_pass", [True, False])
def test_speaker_scope_can_stop_a_booking_at_either_review(plugin, raw, passive, first_pass):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 3, 5, 14, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    scene = {"id": "open", "name": "开馆", "description": "合成测试"}
    seen = []

    def choose(messages, tools):
        assert messages[-1] == {"role": "user", "content": raw}
        shapes = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        assert not shapes[passive]["properties"]
        assert not any(name.startswith("cronjob_") for name in shapes)
        assert ("schedule_once" if seen else "add_run") in shapes
        choice = passive if first_pass or seen else "add_run"
        seen.append(choice)
        args = {"scene_id": "open"} if choice == "add_run" else {}
        return [{"type": "function", "function": {"name": choice, "arguments": json.dumps(args)}}]

    result = plan.booking_time_turn(raw, ("employee", "chat"), now, [scene], [], choose)
    assert result == ("handoff", None, None)
    assert seen == ([passive] if first_pass else ["add_run", passive])


def test_schedule_review_offers_complete_date_and_clock_from_employee_text(plugin):
    from importlib import import_module
    plan = import_module(f"{plugin.__name__}.booking_plan")
    scene = {"id": "close", "name": "闭馆", "description": "闭馆设置"}
    now = datetime(2030, 3, 5, 14, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    quote = "今天北京时间14点47分"
    raw = f"请在{quote}运行闭馆。"

    def choose(messages, tools):
        assert messages[-1]["content"] == raw
        schedule = next(t["function"] for t in tools if t["function"]["name"] == "schedule_once")
        assert schedule["parameters"]["properties"]["time_quote"]["enum"] == [quote]
        return [{"type": "function", "function": {"name": "schedule_once", "arguments": json.dumps(
            {"scene_id": "close", "time_quote": quote})}}]

    assert plan.review_new_run(raw, now, [scene], choose) == ("闭馆", "2030-03-05T14:47")


@pytest.mark.parametrize("choice,expected", [("start_now", True), ("leave_unchanged", False)])
def test_mentor_only_resolves_conflicting_scene_and_hold_votes(plugin, choice, expected):
    booking = plugin.office_booking
    mentor = Mock()
    mentor.bind_tools.return_value.invoke.return_value = AIMessage(content="", tool_calls=[
        {"name": choice, "args": {}, "id": "resolution"}
    ])
    ctx = Mock()
    ctx.model_factory.get_chat_model.return_value = mentor
    raw = "现在运行已登记的闭馆" if expected else "先别运行闭馆"
    result = booking.confirm_scene_now(raw, {"id": "end", "name": "闭馆"}, ctx,
                                       {"scene_booking": {"mentor_model": "local/mentor"}})
    assert result is expected
    call = mentor.bind_tools.return_value.invoke.call_args
    assert call.args[0][-1] == {"role": "user", "content": raw}
    assert call.kwargs["stream"] is False


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
    spec = importlib.util.spec_from_file_location(
        "office_booking_plugin_test", path, submodule_search_locations=[str(path.parent)]
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    return mod


@pytest.mark.parametrize("mismatch", ["none", "passive", "delegate", "wrong_scene", "wrong_time", "timeout"])
def test_parallel_new_booking_keeps_both_independent_checks(plugin, mismatch):
    from contextvars import ContextVar
    from importlib import import_module
    from threading import Barrier

    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 1, 2, 10, 5, tzinfo=ZoneInfo("Asia/Shanghai"))
    scenes = [{"id": "open", "name": "开馆", "description": "早班"},
              {"id": "close", "name": "闭馆", "description": "晚班"}]
    raw = "现在先不要动，帮我预约明天北京时间18:15执行闭馆。"
    together = Barrier(2, timeout=6)
    inherited = ContextVar("agent_state", default=None)
    inherited.set("active")
    seen = []

    def interpret(messages, tools):
        assert messages[-1] == {"role": "user", "content": raw}
        names = {tool["function"]["name"] for tool in tools}
        assert not any(name.startswith("cronjob_") for name in names)
        first = "add_run" in names
        assert inherited.get() == ("active" if first else None)
        seen.append(first)
        together.wait()
        if first:
            name, args = ("message_only", {}) if mismatch == "passive" else ("add_run", {"scene_id": "close"})
        else:
            if mismatch == "timeout":
                raise TimeoutError
            name = "schedule_once"
            args = {"scene_id": "open" if mismatch == "wrong_scene" else "close",
                    "time_quote": "明天北京时间18:16" if mismatch == "wrong_time" else "明天北京时间18:15"}
            if mismatch == "delegate":
                name, args = "reported_speech", {}
        return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]

    def run():
        return plan.booking_time_turn(raw, ("user", "chat"), now, scenes, [], interpret, parallel_review=True)

    if mismatch == "timeout":
        with pytest.raises(TimeoutError):
            run()
    elif mismatch == "none":
        result, waiting, proposal = run()
        assert (result, waiting) == ("propose", None)
        assert proposal == plan.dated_proposal("create_booking", "close", "2030-01-03T18:15", scenes, [], now)
    else:
        assert run() == ("handoff", None, None)
    assert sorted(seen) == [False, True]
    assert plan._REVIEW_SLOT.acquire(blocking=False)
    plan._REVIEW_SLOT.release()


@pytest.mark.parametrize("case", ["move", "decline", "add", "wrong_ref", "missing", "multiple", "ambiguous"])
def test_relative_past_reference_can_only_retime_an_identified_job(plugin, case):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 1, 2, 10, 5, tzinfo=ZoneInfo("Asia/Shanghai"))
    scenes = [{"id": "close", "name": "闭馆", "description": "晚班"}]
    clock = "明天六点" if case == "ambiguous" else "明天北京时间19:25"
    raw = f"请把刚才预约的闭馆改到{clock}执行。"
    jobs = [{"id": "job", "scene_id": "close", "local_time": "2030-01-03T18:15+08:00"}]
    if case == "multiple":
        jobs.append(dict(jobs[0], id="another"))
    if case == "missing":
        jobs.clear()
    seen = []

    def chat(messages, tools):
        assert messages[-1] == {"role": "user", "content": raw}
        names = {tool["function"]["name"] for tool in tools}
        if not seen:
            name, args = "add_run", {"scene_id": "close"}
            if case != "add":
                name = "replace_run"
                args["booking_reference"] = "上周" if case == "wrong_ref" else "刚才预约的"
        else:
            name, args = ("handoff" if case == "decline" else "accept"), {}
        assert name in names
        seen.append(name)
        return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]

    outcome, pending, proposal = plan.booking_time_turn(
        raw, ("staff", "thread"), now, scenes, jobs, chat, parallel_review=True
    )
    if case == "move":
        assert seen == ["replace_run", "accept"] and (outcome, pending) == ("propose", None)
        assert proposal == plan.dated_proposal("move_booking", "job", "2030-01-03T19:25", scenes, jobs, now)
    elif case == "ambiguous":
        assert outcome == "clarify" and proposal is None and pending.target == "job"
        assert pending.operation == "move_booking" and pending.original == raw
    else:
        assert (outcome, pending, proposal) == ("handoff", None, None)
        assert len(seen) == (0 if case in ("missing", "multiple") else 2 if case == "decline" else 1)


@pytest.mark.parametrize("raw", [
    "刚才的闭馆改下", "把昨天下午三点的闭馆改到明天下午三点", "刚才的闭馆改到今天上午八点",
    "刚刚订的闭馆改到明天下午三点或后天上午十点", "把刚才的闭馆改到明天十六点七十分",
])
def test_past_context_keeps_concrete_clocks_and_rejects_invalid_times(plugin, raw):
    from importlib import import_module

    dates = import_module(f"{plugin.__name__}.booking_dates")
    now = datetime(2030, 1, 2, 10, 5, tzinfo=ZoneInfo("Asia/Shanghai"))
    assert not dates.dated_times(raw, now, move_context=True)


@pytest.mark.parametrize("reason", ["occupied", "old_job", "ambiguous", "opted_out", "no_time"])
def test_no_speculative_call_when_ineligible(plugin, reason):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 1, 2, 10, 5, tzinfo=ZoneInfo("Asia/Shanghai"))
    scenes = [{"id": "close", "name": "闭馆", "description": "晚班"}]
    raw = {"no_time": "我想预约闭馆", "ambiguous": "明天六点运行闭馆"}.get(reason, "明天下午六点运行闭馆")
    jobs = [{"id": "job", "scene_id": "close", "local_time": "2030-01-03T20:00+08:00"}] if reason == "old_job" else []
    seen = []

    def decline(messages, tools):
        seen.append([tool["function"]["name"] for tool in tools])
        return [{"type": "function", "function": {"name": "reported_speech", "arguments": "{}"}}]

    if reason == "occupied":
        plan._REVIEW_SLOT.acquire()
    try:
        outcome = plan.booking_time_turn(raw, ("user", "chat"), now, scenes, jobs, decline,
                                         parallel_review=reason != "opted_out")
    finally:
        if reason == "occupied":
            plan._REVIEW_SLOT.release()
    assert outcome == ("handoff", None, None)
    assert len(seen) == (0 if reason == "no_time" else 1)
    assert all("add_run" in row and "schedule_once" not in row for row in seen)


def test_scheduled_scene_prompt_and_scope_across_versions(plugin):
    from importlib import import_module

    book = plugin.office_booking
    plan = import_module(f"{plugin.__name__}.booking_plan")
    scenes = [{"id": "leave", "name": "下班离场"}, {"id": "copy", "name": "下班离场副本"}]
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)
    prompt = plan.scene_prompt("下班离场")
    assert prompt == "执行下班离场"
    job = dict(id="one", name="下班离场", prompt=prompt, trigger="date:2030-01-02T12:00:00+00:00",
               session_key="session", origin_thread_id="thread", task_type="agent", enabled=True, fresh_thread=False)
    legacy = dict(job, id="old", prompt="现在运行已登记的「下班离场」场景。")
    invalid = [dict(job, **change) for change in (
        {"name": "另一个任务"}, {"prompt": "执行下班离场副本"}, {"prompt": "执行下班离场，再开灯"},
        {"origin_thread_id": "other"}, {"session_key": "other"}, {"enabled": False},
    )]
    jobs = book.scoped_jobs([job, legacy, *invalid], "session", "thread", scenes, now)
    assert [(row["id"], row["scene_id"]) for row in jobs] == [("one", "leave"), ("old", "leave")]


@pytest.mark.parametrize(
    ("name", "args", "accepted"),
    [
        ("schedule_once", {"scene_id": "close", "time_quote": "明天十八点"}, True),
        ("schedule_once", {"scene_id": "close", "time_quote": "明天六点"}, False),
        ("schedule_once", {"scene_id": "close", "time_quote": "十八点"}, False),
        ("schedule_once", {"scene_id": "close", "time_quote": "明天"}, False),
        ("schedule_once", {"scene_id": "close", "time_quote": ["明天十八点"]}, False),
        ("schedule_once", {"scene_id": "open", "time_quote": "明天十八点"}, False),
        ("schedule_once", {"scene_id": [], "time_quote": "明天十八点"}, False),
        ("answer_in_words", {}, False),
        ("accept", {}, False),
    ],
)
def test_direct_booking_review_matches_independently_extracted_fields(plugin, name, args, accepted):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    scenes = [{"id": "close", "name": "闭馆", "description": "闭馆配置"},
              {"id": "open", "name": "开馆", "description": "开馆配置"}]
    proposal = ("cronjob_create", {"name": "闭馆", "prompt": plan.scene_prompt("闭馆"), "trigger": "date:2030-01-03T18:00:00+00:00"})
    raw = "明天十八点运行闭馆"

    def chat(messages, tools):
        assert messages[-1] == {"role": "user", "content": raw}
        assert "2030-01-03T18:00" not in messages[0]["content"]
        assert all(tool["function"]["name"] != "accept" for tool in tools)
        return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]

    now = datetime(2030, 1, 2, 10, tzinfo=timezone.utc)
    assert (plan.review_time_proposal(raw, None, proposal, now, scenes, [], chat) == proposal) is accepted


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("周三下午三点", "2028-09-13T15:00"),
        ("后天早上九点", "2028-09-14T09:00"),
        ("明天六点", None),
    ],
)
def test_booking_review_resolves_quoted_calendar_time(plugin, phrase, expected):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    scene = {"id": "close", "name": "闭馆", "description": "闭馆配置"}
    now = datetime(2028, 9, 12, 10, tzinfo=timezone(timedelta(hours=8)))
    raw = f"请在{phrase}运行闭馆。"

    def chat(messages, tools):
        assert messages[-1]["content"] == raw
        arguments = json.dumps({"scene_id": "close", "time_quote": phrase})
        return [{"type": "function", "function": {"name": "schedule_once", "arguments": arguments}}]

    assert plan.review_new_run(raw, now, [scene], chat) == (("闭馆", expected) if expected else None)


@pytest.mark.parametrize(("tool", "job_id", "hour", "accepted"), [
    ("reschedule", "j1", "18:00", True),
    ("reschedule", "j2", "18:00", False),
    ("reschedule", "j1", "06:00", False),
    ("handoff", "j1", "18:00", False),
    ("supply_words", "j1", "18:00", False),
])
def test_move_reply_checks_booking_and_time_independently(plugin, tool, job_id, hour, accepted):
    from importlib import import_module

    plan = import_module(f"{plugin.__name__}.booking_plan")
    now = datetime(2030, 1, 2, 10, tzinfo=timezone.utc)
    scene = {"id": "close", "name": "闭馆", "description": "闭馆配置"}
    jobs = [
        {"id": "j1", "scene_id": "close", "local_time": "2030-01-04T18:00"},
        {"id": "j2", "scene_id": "close", "local_time": "2030-01-05T18:00"},
    ]
    times = ("2030-01-03T06:00", "2030-01-03T18:00")
    original, reply = "把四号闭馆的预约挪到明天六点。", "下午那个。"
    if tool == "supply_words":
        original = "写一封通知，说把四号闭馆的预约挪到明天六点。"
    prior = plan.PendingTime(("user", "thread"), original, "move_booking", "j1", "snapshot", times, timezone.utc)
    proposal = plan.dated_proposal("move_booking", "j1", times[1], [scene], jobs, now)

    def chat(messages, tools):
        if tools[0]["function"]["name"] == "change_existing_booking":
            assert messages[1:] == [{"role": "user", "content": original}]
            purpose = "supply_words" if tool == "supply_words" else "change_existing_booking"
            return [{"type": "function", "function": {"name": purpose, "arguments": "{}"}}]
        assert tool != "supply_words"
        assert [m["content"] for m in messages if m["role"] == "user"] == [original, reply]
        fields = tools[0]["function"]["parameters"]["properties"]
        assert fields["booking_id"]["enum"] == ["j1", "j2"]
        assert fields["local_time"]["enum"] == list(times)
        args = {"booking_id": job_id, "local_time": f"2030-01-03T{hour}"} if tool == "reschedule" else {}
        return [{"type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]

    assert (plan.review_time_proposal(reply, prior, proposal, now, [scene], jobs, chat) == proposal) is accepted


@pytest.mark.parametrize("move", [True, False])
@pytest.mark.parametrize("case", ["title", "alias", "family", "category", "reply", "missing"])
def test_booking_scope_uses_original_and_reply_for_the_selected_scene(plugin, move, case):
    book = plugin.office_booking
    room = {"devices": [{"label": "色温灯1", "display_name": "筒灯"}, {"label": "开关面板2", "product_type": 13}]}
    scenes = [{"id": "leave", "name": "筒灯节能"}, {"id": "other", "name": "开关面板2"}]
    jobs = [{"id": "job", "scene_id": "leave"}]
    operation, target = ("move_booking", "job") if move else ("create_booking", "leave")
    waiting = SimpleNamespace(operation=operation, target=target)
    proposal = (("cronjob_update", {"cron_id": target}) if move else
                ("cronjob_create", {"name": "筒灯节能", "prompt": "执行筒灯节能"}))
    raw, reply = "明天七点运行筒灯节能", "晚上七点"
    if case == "missing":
        room = None
    if case == "alias":
        raw += "，筒灯除外"
    if case == "family":
        raw += "，别动开关面板"
    if case == "category":
        raw += "，开关不动"
    if case == "reply":
        reply += "，开关面板２除外"
    assert book.fixed_scope(room, scenes, jobs, (raw,), waiting, None) is (case in ("title", "reply"))
    assert book.fixed_scope(room, scenes, jobs, (raw, reply), None, proposal) is (case == "title")


@pytest.mark.parametrize("case", [
    "conflict", "pending", "job", "reply", "changed", "legacy", "plain", "untitled", "multiple", "missing",
])
def test_new_booking_conflict_is_limited_to_an_unambiguous_new_turn(plugin, case):
    book = plugin.office_booking
    scene = {"id": "leave", "name": "灯光离场"}
    directory = {"revision": "current", "scenes": [scene]}
    turn = book.BookingTurn({}, "执行灯光离场，窗帘别动", "m", [], delegated_revision="current",
                            room={"devices": [{"label": "窗帘1", "product_type": 6}]})
    if case == "plain":
        turn.raw = "明天七点执行灯光离场"
    if case == "untitled":
        turn.raw = "只动窗帘"
    if case == "changed":
        turn.delegated_revision = "before"
    if case == "legacy":
        turn.delegated_revision = None
    if case == "multiple":
        directory["scenes"].append({"id": "welcome", "name": "迎宾"})
    if case == "missing":
        turn.room = None
    if case == "reply":
        turn.time_reply = []
    jobs = [{"id": "old"}] if case == "job" else []
    issue = book.new_booking_scope_issue(turn, directory, jobs, object() if case == "pending" else None)
    assert bool(issue) is (case == "conflict")


def test_scheduled_retry_reuses_field_receipt_after_effect(plugin, tmp_path, monkeypatch):
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(dict(actor="17", thread="t", room_advice=True, room_lamp_control=True,
                                       web_score_key_file="fixture.key")))
    monkeypatch.setenv("MOSSWORK_LAMP_BINDING", str(binding))
    monkeypatch.setattr(plugin, "runtime_config", lambda request: request.config)
    written = []

    def record(request, policy, text, message, *args, connection):
        assert not connection.in_transaction
        written.append((text, message))
        if len(written) == 1:
            raise RuntimeError("lost after effect")
        return plugin.chat_reply("fixture receipt")

    monkeypatch.setattr(plugin, "_route_room", record)
    def deliver(attempt, occurrence, trusted, raw="运行测试场景"):
        cfg = dict(user="17", thread_id="t", mosswork_cron_occurrence=trusted)
        last = HumanMessage(content=raw, id=attempt, additional_kwargs={"mosswork_cron_occurrence": occurrence})
        request = SimpleNamespace(state={"messages": [last]}, config={"configurable": cfg})
        return plugin.route(request).result[0].content

    first, second = "a" * 64, "b" * 64
    with pytest.raises(RuntimeError, match="lost after effect"):
        deliver("attempt-1", first, first)
    assert "已受理" in deliver("attempt-2", first, first)
    assert "无法匹配" in deliver("attempt-3", first, first, "改成另外一个场景")
    assert "无法核对" in deliver("attempt-4", second, None)
    assert "无法核对" in deliver("attempt-5", "invalid", "invalid")
    assert deliver("attempt-6", second, second) == "fixture receipt"
    assert written == [("运行测试场景", "cron:" + first), ("运行测试场景", "cron:" + second)]


@pytest.mark.asyncio
async def test_employee_booking_survives_chat_switch_and_retry(plugin, monkeypatch, tmp_path):
    if "origin_thread_id" not in CronCreateSpec.__dataclass_fields__:
        pytest.skip("requires thread-bound native cron")
    db = SqlitePool(tmp_path / "mosswork.db")
    run_migrations(db)
    services = build_shared_services(db=db, paths=PathLayout(tmp_path), config=MossworkConfig())
    repos = services.repos
    uid = repos.user_repo.create(username="synthetic", password_hash="unused", role="user")
    aid = new_ulid()
    repos.agent_repo.create(agent_id=aid, user_id=uid, name="synthetic agent")
    registry = ThreadRegistry(session_repo=repos.session_repo, thread_repo=repos.thread_repo)
    tid = await registry.get_or_create(
        agent_id=aid, user_id=uid, channel_type="dashboard", channel_subject_id=str(uid)
    )
    session = registry.dashboard_key(agent_id=aid, user_id=uid)
    gateway = SimpleNamespace(thread_registry=registry, require_session=lambda a, s: registry.get_session(s))
    agent_manager = SimpleNamespace(
        get_row=lambda agent: None,
        default_mcp_servers=lambda agent: [],
        merge_turn_mcp_servers=lambda *args, **kwargs: [],
        default_knowledge_base_ids=lambda agent: [],
    )
    delivery = CronDeliveryService(gateway=gateway, agent_manager=agent_manager, repos=repos)
    manager = CronManager(gateway=gateway, delivery_service=delivery, repos=repos, timezone="Asia/Shanghai")
    await manager.boot(paused=True)
    config = {"configurable": {"agent_id": aid, "thread_id": tid, "user": str(uid), "session_key": session}}
    monkeypatch.setattr(plugin, "runtime_config", lambda r: config)
    tools = build_cronjob_tools(manager)
    scene = {"id": "leave", "name": "闭馆测试", "description": "合成场景", "steps": [], "revision": "a" * 64}
    policy = dict(
        actor=str(uid),
        thread=tid,
        room_advice=True,
        room_lamp_control=True,
        web_score_key_file="fixture",
        registered_scenes=[scene],
        scene_booking={"timezone": "Asia/Shanghai", "mentor_model": "local/mentor"},
    )
    binding = tmp_path / "employee.json"
    binding.write_text(json.dumps(policy), encoding="utf8")
    monkeypatch.setenv("MOSSWORK_LAMP_BINDING", str(binding))
    observed = datetime.now(timezone.utc).isoformat()
    snapshot = dict(
        devices=[dict(label="灯1", product_type=3, demo_lamp=True, online=True, state={"power": False})],
        observed_at=observed,
    )
    monkeypatch.setattr(plugin, "read_status", lambda *a, **k: snapshot)
    room = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
    raw_inputs = []
    separate = "现在单独打开灯1"
    make_stale = []

    def decision(messages, **kwargs):
        text = messages[-1].content
        raw_inputs.append(text)
        if text == separate:
            # After the slow conversation decision the new observation can change the outcome.
            make_stale.append(len(make_stale))
        target, action = {
            "这里有哪些设备": ("room", "list_devices"),
            "先不约了": (None, "hold"),
            separate: ("灯1", "turn_on") if len(make_stale) == 1 else (None, "hold"),
            # Even if the room model mistakes a bare time answer for an action,
            # the pending time resolution must never issue a device command.
            "下午七点": ("灯1", "turn_on"),
        }.get(text, (None, "future_rule"))
        return AIMessage(
            content=json.dumps(
                dict(
                    mode="advice",
                    model="home-decision-9b",
                    executed=False,
                    inference_ms=7,
                    observed_at=observed,
                    target=target,
                    action=action,
                )
            )
        )

    room.invoke.side_effect = decision
    mentor = Mock()
    raw = "明天七点再运行闭馆测试"
    explicit = "明天下午七点再运行闭馆测试"
    clock_checks = {"明天下午四点零五分": (16, 5), "明早七点三十五分": (7, 35)}
    quotes = {f"{label}再运行闭馆测试": label for label in clock_checks}
    trace = []

    def chat(schema, *, tool_choice):
        def invoke(messages, config, *, stream):
            assert stream is False
            trace.append(messages[-1]["content"])
            names = [s["function"]["name"] for s in schema]
            if "select_time" in names:
                if messages[-1]["content"] == separate:
                    name, args = "new_request", {}
                else:
                    name, args = "select_time", {"position": 2}
            elif "schedule_once" in names:
                quote = quotes.get(messages[-1]["content"], "明天下午七点")
                name, args = "schedule_once", {"scene_id": "leave", "time_quote": quote}
            elif "accept" in names:
                name, args = "accept", {}
            else:
                assert "add_run" in names
                name, args = "add_run", {"scene_id": "leave"}
            return AIMessage(content="", tool_calls=[dict(name=name, args=args, id="tool")])

        return SimpleNamespace(invoke=invoke)

    mentor.bind_tools.side_effect = chat
    ctx = Mock()
    ctx.model_factory.get_chat_model.return_value = mentor
    middleware = plugin.LampTurn(ctx)
    fallback = AsyncMock(side_effect=AssertionError("Unexpected generic agent fallback"))

    async def turn(text, mid, prior=None):
        request = SimpleNamespace(
            state={"messages": [*(prior or []), HumanMessage(content=text, id=mid)]}, tools=tools, model=room
        )
        return (await middleware.awrap_model_call(request, fallback)).result[0]

    try:
        # Even if both simulated model reviews collapse the request into a
        # plain fixed scene, a named exception cannot be lost in a cron prompt.
        exceptions = [explicit + "，别动灯1", raw + "，灯１保留"]
        for i, limited in enumerate(exceptions):
            mid = f"override-{i}"
            refused = await turn(limited, mid)
            assert not manager.list_by_agent(aid)
            assert "整套场景" in refused.content and "没有" in refused.content
            assert (await turn(limited, mid)).content == refused.content
            assert not manager.list_by_agent(aid)
            assert limited in raw_inputs and limited in trace
        q = await turn(raw, "first")
        assert "07:00" in q.content and "19:00" in q.content
        assert not manager.list_by_agent(aid)
        answer = "下午七点，别动灯1"
        refused = await turn(answer, "time-override", [q])
        assert "整套场景" in refused.content and not manager.list_by_agent(aid)
        assert raw_inputs[-1] == answer and answer in trace
        before_query = len(trace)
        listing = await turn("这里有哪些设备", "inventory", [q])
        assert "1 台" in listing.content and listing.additional_kwargs["office_booking_time"] == q.additional_kwargs["office_booking_time"]
        hold = await turn("先不约了", "hold", [listing])
        assert "暂缓" in hold.content and "office_booking_time" not in hold.additional_kwargs
        assert not manager.list_by_agent(aid) and len(trace) == before_query
        with monkeypatch.context() as changed:
            # Simulate expiry during mentor inference, without delaying the suite.
            changed.setattr(plugin, "room_sample_current", lambda sample: len(make_stale) != 1)
            resolved = await turn(separate, "different", [q])
        assert len(make_stale) == 2 and "保持设备现状" in resolved.content
        assert not manager.list_by_agent(aid)
        r = await turn("下午七点", "second", [HumanMessage(content=raw, id="first"), q, listing])
        jobs = manager.list_by_agent(aid)
        assert len(jobs) == 1 and jobs[0].cron_id in r.content and "19:00" in r.content
        assert jobs[0].origin_thread_id == tid
        assert jobs[0].prompt == "执行闭馆测试"
        assert (await turn("下午七点", "second", [q])).content == r.content
        direct = await turn(explicit, "third")
        both = manager.list_by_agent(aid)
        assert len(both) == 2 and all(row.origin_thread_id == tid for row in both)
        assert any(row.cron_id in direct.content and row.cron_id != jobs[0].cron_id for row in both)
        assert all(row.trigger == jobs[0].trigger for row in both)
        assert raw in trace and explicit in trace and "下午七点" in trace
        direct = await turn(explicit, "third")
        assert len(manager.list_by_agent(aid)) == 2
        assert raw_inputs == [*exceptions, raw, answer, "这里有哪些设备", "先不约了", separate, separate, "下午七点", explicit]
        # Check the persisted UTC trigger, including the date, before any test jobs can run.
        zone = ZoneInfo("Asia/Shanghai")
        for i, (text, quote) in enumerate(quotes.items()):
            prev = {job.cron_id for job in manager.list_by_agent(aid)}
            next_date = datetime.now(zone).date() + timedelta(days=1)
            mid = f"minute-{i}"
            reply = await turn(text, mid)
            added, = [job for job in manager.list_by_agent(aid) if job.cron_id not in prev]
            assert added.cron_id in reply.content and added.origin_thread_id == tid
            assert added.trigger.startswith("date:")
            local = datetime.fromisoformat(added.trigger[5:]).astimezone(zone)
            assert local.date() == next_date and (local.hour, local.minute) == clock_checks[quote]
            assert (await turn(text, mid)).content == reply.content
            assert len(manager.list_by_agent(aid)) == len(prev) + 1
            await manager.delete(added.cron_id)
        other = "another-thread"
        repos.thread_repo.insert(
            thread_id=other, agent_id=aid, user_id=uid, channel_type="dashboard", session_key=session
        )
        await registry.rebind(session_key=session, thread_id=other, agent_id=aid)
        command = command_from_row(jobs[0])
        assert command.resolve_session(gateway).thread_id == tid
        assert registry.get_session(session).thread_id == other

        async def run_in_session(agent, key, action):
            assert (agent, key) == (aid, session)
            return await action()

        gateway.run_in_session = run_in_session
        fired = asyncio.Event()

        async def accept_delivery(dispatch, destination):
            from moss_harness.request import ChatRequest

            assert dispatch.prompt == jobs[0].prompt and destination.thread_id == tid
            parsed = ChatRequest.coerce(await delivery._build_agent_request(dispatch, destination))
            assert parsed.thread_id == tid and parsed.user == str(uid)
            message, = parsed.normalize_messages()
            assert isinstance(message, HumanMessage) and message.content == "执行闭馆测试"
            stamp = parsed.to_runnable_config()["configurable"]["mosswork_cron_occurrence"]
            assert plugin.field_message_id(message) == "cron:" + stamp
            fired.set()

        delivered = AsyncMock(side_effect=accept_delivery)
        monkeypatch.setattr(delivery, "_deliver_agent", delivered)
        trigger = "date:" + (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
        await manager.update(jobs[0].cron_id, trigger=trigger)
        manager.resume()
        await asyncio.wait_for(fired.wait(), timeout=8)
        assert delivered.await_args.args[1].thread_id == tid
        assert registry.get_session(session).thread_id == other
        completed = manager.get(jobs[0].cron_id)
        assert not completed.enabled and completed.last_status == "ok"
        assert repos.cron_repo.take_due_date(completed) is None
        await manager.reload_from_db()
        assert delivered.await_count == 1
        old_trigger = trigger
        with pytest.raises(MossworkError, match="scheduled scene has changed"):
            await manager.update(
                jobs[0].cron_id,
                name="conflicting update",
                expected_scene=(tid, "wrong trigger", jobs[0].prompt),
            )
        assert manager.get(jobs[0].cron_id).trigger == old_trigger
        await manager.delete(jobs[0].cron_id)
        retry = await turn("下午七点", "second", [q])
        assert "没有这笔待执行" in retry.content
        assert len(manager.list_by_agent(aid)) == 1
        repos.thread_repo.delete(tid)
        with pytest.raises(ValueError, match="no longer available"):
            await delivery.deliver(command)
        assert delivered.await_count == 1
        with pytest.raises(ValueError, match="no longer available"):
            command.resolve_session(gateway)
    finally:
        for job in manager.list_by_agent(aid):
            await manager.delete(job.cron_id)
        await manager.shutdown()
        await asyncio.sleep(0)
        db.close()


def _registered_review(plugin):
    booking = plugin.office_booking
    with booking._REVIEW_LOCK:
        assert not booking._PRIMING
        booking._NAME_REVIEWS.clear()
        booking._NEXT_PRIME.clear()
    from importlib import import_module
    plan = import_module(f"{plugin.__name__}.office_scene_plan")
    scene = {"id": "closing", "name": "晚间闭馆", "description": "按登记计划闭馆"}
    entry = dict(scene, revision="d" * 64, steps=[])
    policy = {"actor": "a", "thread": "t", "registered_scenes": [entry],
              "scene_booking": {"mentor_model": "local/mentor"}}
    policy["direct_scene_approvals"] = {scene["id"]: plan.direct_approval_key(
        policy, entry["id"], entry["revision"], entry["description"])}
    ctx = Mock()
    call = ctx.model_factory.get_chat_model.return_value.bind_tools.return_value.invoke
    call.return_value = AIMessage(content="", tool_calls=[{"name": "start_now", "args": {}, "id": "fresh"}])
    return booking, scene, policy, ctx, call


@pytest.mark.parametrize("case", ["unregistered", "disabled", "question", "negated", "time", "cancel", "legacy"])
def test_local_review_only_for_exact_preapproved_titles(plugin, case):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    raw = {"question": "晚间闭馆？", "negated": "晚间闭馆先别执行", "time": "八点晚间闭馆",
           "cancel": "取消晚间闭馆"}.get(case, scene["name"])
    if case == "disabled":
        policy["local_scene_name_review"] = False
    if case == "unregistered":
        policy["direct_scene_approvals"].clear()
    call.return_value = AIMessage(content="", tool_calls=[])
    local = Mock(return_value=None if case == "legacy" else True)
    assert not booking.confirm_scene_now(raw, scene, ctx, policy, local_review=local)
    assert call.call_count == 1 and call.call_args.args[0][-1]["content"] == raw
    assert local.call_count == int(case == "legacy")


@pytest.mark.parametrize("review,expected", [(True, True), (False, False), (None, True)])
def test_read_then_title_with_background_review_disabled(plugin, review, expected):
    """A device query should not queue the mentor in front of a local title review."""
    booking, scene, policy, ctx, call = _registered_review(plugin)
    policy["prime_scene_name_review"] = False
    local = Mock(return_value=review)
    assert not booking.prepare_scene_name(ctx, policy)
    assert not booking._PRIMING and not booking._NEXT_PRIME
    ctx.model_factory.get_chat_model.assert_not_called()

    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy, local_review=local) is expected
    local.assert_called_once_with()
    assert call.call_count == int(review is None)
    policy["direct_scene_approvals"].clear()
    assert booking._review_key(scene["name"], scene, policy) is None
    assert not booking.prepare_scene_name(ctx, policy)


def test_local_vote_does_not_outlive_or_replace_the_grant(plugin):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    def revoke():
        policy["direct_scene_approvals"].clear()
        return True
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy, local_review=lambda: True)
    assert not booking.confirm_scene_now(scene["name"], scene, ctx, policy, local_review=revoke)
    assert not call.called and not booking._NAME_REVIEWS


def test_scene_name_review_is_short_lived_and_cannot_extend_itself(plugin, monkeypatch):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    now = [10.]
    monkeypatch.setattr(booking, "monotonic", lambda: now[0])
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    call.return_value = AIMessage(content="", tool_calls=[{"name": "leave_unchanged", "args": {}, "id": "veto"}])
    now[0] += booking._REVIEW_SECONDS - 0.5
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert not booking.confirm_scene_now(scene["name"], scene, None, policy)
    assert call.call_count == 1
    now[0] += 0.5
    assert not booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert not booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert call.call_count == 3


@pytest.mark.parametrize("text", ["晚间闭馆？", "晚间闭馆，别动", "晚间闭馆，筒灯别关", "预约晚间闭馆", " 晚间闭馆", "晚间闭馆。"])
def test_no_reuse_for_any_change_to_the_original_words(plugin, text):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    call.return_value = AIMessage(content="", tool_calls=[])
    assert not booking.confirm_scene_now(text, scene, ctx, policy)
    assert call.call_count == 2
    assert call.call_args.args[0][-1]["content"] == text


@pytest.mark.parametrize("change", ["actor", "thread", "grant", "mentor", "disabled", "revision", "catalog", "description"])
def test_name_review_does_not_cross_a_registration_boundary(plugin, change):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    call.return_value = AIMessage(content="", tool_calls=[])
    if change in ("actor", "thread"):
        policy[change] = "something-else"
    elif change == "grant":
        policy["direct_scene_approvals"].clear()
    elif change == "mentor":
        policy["scene_booking"]["mentor_model"] = "local/other"
    elif change == "revision":
        policy["registered_scenes"][0]["revision"] = "e" * 64
    elif change == "description":
        scene["description"] = "不同的说明"
    elif change == "catalog":
        policy["registered_scenes"].append(dict(policy["registered_scenes"][0], id="second", name="另一套"))
    elif change == "disabled":
        policy["reuse_scene_name_review"] = False
    assert not booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert call.call_count == 2


def test_only_a_single_positive_empty_tool_decision_can_be_reused(plugin):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    action = {"name": "start_now", "args": {}, "id": "yes"}
    for tools in ([], [dict(action, args={"wrong": 1})], [action, action], [dict(action, name="leave_unchanged")]):
        call.return_value = AIMessage(content="", tool_calls=tools)
        assert not booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert not booking._NAME_REVIEWS
    assert call.call_count == 4


def test_scene_review_storage_is_bounded_and_contains_no_raw_text(plugin):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    first, = booking._NAME_REVIEWS
    assert isinstance(first, bytes) and len(first) == 32
    for k in range(64):
        booking._remember_review(bytes([k]) * 32)
    assert len(booking._NAME_REVIEWS) == 64
    assert not booking._reviewed(first)


def test_prepare_isolated_name_only_once_and_does_not_extend_ttl(plugin, monkeypatch):
    from contextvars import ContextVar
    from threading import Event

    booking, scene, policy, ctx, call = _registered_review(plugin)
    now = [5.0]
    monkeypatch.setattr(booking, "monotonic", lambda: now[0])
    local = ContextVar("raw_turn", default=None)
    local.set("employee utterance")
    seen = []
    started, release = Event(), Event()

    def score(messages, *a, **kw):
        seen.append((messages[-1], local.get()))
        started.set()
        assert release.wait(3)
        return call.return_value

    call.side_effect = score
    assert booking.prepare_scene_name(ctx, policy)
    try:
        assert started.wait(3)
        assert not booking.prepare_scene_name(ctx, policy)
        key = booking._review_key(scene["name"], scene, policy)
        future = booking._PRIMING[key]
        assert not booking._reviewed(key)
    finally:
        release.set()
    assert future.result(timeout=3)
    assert seen == [({"role": "user", "content": scene["name"]}, None)]
    now[0] += 599
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert not booking.prepare_scene_name(ctx, policy)
    assert call.call_count == 1
    now[0] += 1
    call.side_effect = None
    call.return_value = AIMessage(content="", tool_calls=[])
    assert not booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert call.call_count == 2


@pytest.mark.parametrize("mode", ["no_booking", "disabled", "no_reuse", "revoked", "ambiguous", "no_context"])
def test_no_background_request_without_scope(plugin, mode):
    booking, _, policy, ctx, call = _registered_review(plugin)
    if mode == "no_booking":
        policy.pop("scene_booking")
    elif mode == "disabled":
        policy["prime_scene_name_review"] = False
    elif mode == "no_reuse":
        policy["reuse_scene_name_review"] = False
    elif mode == "revoked":
        policy["direct_scene_approvals"].clear()
    elif mode == "ambiguous":
        policy["registered_scenes"].append(dict(policy["registered_scenes"][0], name="另一套", id="second"))
    else:
        ctx = None
    assert not booking.prepare_scene_name(ctx, policy)
    assert not booking._PRIMING and not booking._NAME_REVIEWS and not call.called


@pytest.mark.parametrize("mode", ["positive", "veto", "malformed", "failed", "revoked"])
def test_first_request_can_join_preparation_without_replaying_or_enlarging_it(plugin, mode, monkeypatch):
    from threading import Event

    booking, scene, policy, ctx, call = _registered_review(plugin)
    hold, started = Event(), Event()
    attempts = []

    def score(messages, **kw):
        attempts.append(messages[-1]["content"])
        started.set()
        assert hold.wait(3)
        if mode == "failed":
            raise ValueError("mentor unavailable")
        if mode == "veto":
            return AIMessage(content="", tool_calls=[{"id": "no", "name": "leave_unchanged", "args": {}}])
        if mode == "malformed":
            return AIMessage(content="", tool_calls=[])
        return call.return_value

    call.side_effect = score
    assert booking.prepare_scene_name(ctx, policy)
    try:
        assert started.wait(3)
        future, = booking._PRIMING.values()
        wait = future.result

        def join(**kw):
            if mode == "revoked":
                policy["direct_scene_approvals"].clear()
            hold.set()
            return wait(**kw)

        monkeypatch.setattr(future, "result", join)
        if mode == "failed":
            with pytest.raises(ValueError, match="mentor unavailable"):
                booking.confirm_scene_now(scene["name"], scene, ctx, policy)
        else:
            assert booking.confirm_scene_now(scene["name"], scene, ctx, policy) is (mode == "positive")
    finally:
        hold.set()
    assert len(attempts) == (2 if mode == "failed" else 1)
    assert not booking.prepare_scene_name(ctx, policy)


def test_prime_start_failure_cannot_block_a_read_or_create_a_positive(plugin, monkeypatch):
    booking, scene, policy, ctx, call = _registered_review(plugin)
    monkeypatch.setattr(booking.Thread, "start", Mock(side_effect=RuntimeError("thread unavailable")))
    assert not booking.prepare_scene_name(ctx, policy)
    assert not booking._PRIMING and not booking._NAME_REVIEWS and not call.called
    assert booking.confirm_scene_now(scene["name"], scene, ctx, policy)
    assert call.call_count == 1
