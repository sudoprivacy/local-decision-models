from datetime import datetime, timedelta
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_booking_pending import bind_time, possible_times, resolve_time


NOW = datetime.fromisoformat("2028-12-31T23:57+08:00")
SCENES = [{"id": "work", "name": "交班", "description": "合成场景"}]
JOBS = [{"id": "A", "scene_id": "work", "local_time": "2029-01-03T05:30"}]
OWNER = ("user", "session")
TIMES = ("2029-01-01T06:00", "2029-01-01T18:00")


@pytest.fixture(autouse=True)
def recognizer_dependencies():
    pytest.importorskip("recognizers_date_time")


def decision(key):
    def choose(state, question, options):
        if set(options) == {True, False}:
            return key not in ("clarify", "handoff")
        assert key in options
        return key
    return choose


def pending(op="create_booking", target="work"):
    decisions = iter([True, op == "move_booking", (op, target)])
    return bind_time("明天六点安排交班", OWNER, NOW, SCENES, JOBS,
                     lambda state, question, options: next(decisions))


def test_create_stays_a_new_job_despite_existing_booking_and_date_rollover():
    state = pending()
    outcome, (name, args) = resolve_time("下午的那个", state, OWNER, NOW + timedelta(minutes=5),
                                         SCENES, JOBS, decision(TIMES[1]))
    assert outcome == "propose" and name == "cronjob_create"
    assert args["name"] == "交班" and args["trigger"] == "date:2029-01-01T10:00:00+00:00"


def test_reschedule_edits_only_bound_job_and_checks_the_latest_snapshot():
    state = pending("move_booking", "A")
    later = NOW + timedelta(minutes=5)
    outcome, (name, args) = resolve_time("早上", state, OWNER, later, SCENES, JOBS, decision(TIMES[0]))
    assert (outcome, name, args) == ("propose", "cronjob_update", {"cron_id": "A", "trigger": "date:2028-12-31T22:00:00+00:00"})
    for jobs in ([], [{**JOBS[0], "local_time": "2029-01-03T06:30"}]):
        assert resolve_time("早上", state, OWNER, later, SCENES, jobs, None) == ("stale", None)


@pytest.mark.parametrize("owner", [("b", "session"), ("user", "another")])
def test_no_cross_thread_or_legacy_time_only_binding(owner):
    assert resolve_time("下午", pending(), owner, NOW, SCENES, JOBS, None) == ("handoff", None)
    assert resolve_time("下午", ("原话", "time"), OWNER, NOW, SCENES, JOBS, None) == ("handoff", None)


@pytest.mark.parametrize("answer", ["clarify", "handoff"])
def test_new_request_or_incomplete_reply_does_not_submit(answer):
    assert resolve_time("补充原话", pending(), OWNER, NOW, SCENES, JOBS, decision(answer)) == ("handoff", None)


def test_past_time_deleted_scene_and_changed_scene_cannot_dispatch():
    state = pending()
    assert resolve_time("早上", state, OWNER, NOW + timedelta(hours=9), SCENES, JOBS, decision(TIMES[0])) == ("stale", None)
    assert resolve_time("下午", state, OWNER, NOW, [], [], None) == ("stale", None)
    assert resolve_time("下午", state, OWNER, NOW, [{**SCENES[0], "name": "另一项"}], JOBS, None) == ("stale", None)


@pytest.mark.parametrize(("raw", "expected"), [
    ("明天六点安排交班。", TIMES),
    ("明早六点安排交班。", ()),
    ("明天 06:00 安排交班。", ()),
    ("明天零点安排交班。", ()),
    ("预约交班。", ()),
    ("明天六点或后天七点安排交班。", ()),
])
def test_only_one_ambiguous_dated_clock_enters_this_path(raw, expected):
    pytest.importorskip("recognizers_date_time")
    assert possible_times(raw, NOW) == expected

def test_conflicting_reply_only_offers_nonwriting_choices():
    seen = {}
    def choose(state, question, options):
        seen.update(options)
        return True
    assert resolve_time("后天七点半再说", pending(), OWNER, NOW, SCENES, JOBS, choose) == ("handoff", None)
    assert set(seen) == {True, False}


def test_question_can_handoff_even_with_exact_clock():
    assert resolve_time("下午六点这个选择是什么意思？", pending(), OWNER, NOW,
                        SCENES, JOBS, decision("handoff")) == ("handoff", None)

def test_mentor_can_only_complete_original_job_and_cannot_send_foreign_history():
    import json
    from scene_booking_mentor_time import booking_time_turn

    def call(name, **args):
        return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]

    def first(messages, tools):
        assert messages[-1]["content"] == "明天六点再运行交班"
        assert "add_run" in {t["function"]["name"] for t in tools}
        return call("add_run", scene_id="work")
    state, bound, job = booking_time_turn("明天六点再运行交班", OWNER, NOW, SCENES, JOBS, first)
    assert state == "clarify" and job is None
    def reply(messages, tools):
        if tools[0]["function"]["name"] == "accept":
            return call("accept")
        assert messages[-1]["content"] == "下午六点"
        assert {t["function"]["name"] for t in tools} == {"select_time", "clarify", "handoff"}
        return call("select_time", position=2)
    state, pending_again, job = booking_time_turn("下午六点", OWNER, NOW, SCENES, JOBS, reply, pending=bound)
    assert state == "propose" and pending_again is None and job[0] == "cronjob_create"
    assert booking_time_turn("下午六点", ("foreign", "session"), NOW, SCENES, JOBS, None,
                             pending=bound) == ("handoff", None, None)
    for bad in [call("move_booking", booking_id="A"), call("select_time", position=True),
                call("select_time", position=2, booking_id="A"), call("select_time", position=1)]:
        assert booking_time_turn("下午六点", OWNER, NOW, SCENES, JOBS, lambda *_: bad,
                                 pending=bound) == ("handoff", None, None)


def test_stale_or_legacy_binding_never_reaches_chat():
    from scene_booking_mentor_time import booking_time_turn
    from dataclasses import replace
    assert booking_time_turn("下午", OWNER, NOW, SCENES, JOBS, None,
                             pending=("旧记录", "time")) == ("handoff", None, None)
    assert booking_time_turn("下午", OWNER, NOW, SCENES, JOBS, None,
                             pending=replace(pending(), snapshot="changed")) == ("stale", None, None)

def test_explicit_dated_run_goes_straight_to_create_without_a_followup_or_existing_job_ids():
    import json
    from scene_booking_mentor_time import booking_time_turn
    def chat(messages, tools):
        if tools[0]["function"]["name"] == "accept":
            return [{"type": "function", "function": {"name": "accept", "arguments": "{}"}}]
        assert JOBS[0]["local_time"] not in messages[0]["content"]
        assert all(tool["function"]["name"] != "ask_create_time" for tool in tools)
        return [{"type": "function", "function": {"name": "add_run", "arguments": json.dumps({"scene_id": "work"})}}]
    status, waiting, (name, args) = booking_time_turn("明天下午六点再运行交班", OWNER, NOW, SCENES, JOBS, chat)
    assert (status, waiting, name, args["trigger"]) == ("propose", None, "cronjob_create", "date:2029-01-01T10:00:00+00:00")


@pytest.mark.parametrize("ref", ["交班", "凭空杜撰的原话", "", None])
def test_replacement_requires_verbatim_evidence_beyond_a_scene_name(ref):
    import json
    from scene_booking_scope import scope_target
    calls = [{"type": "function", "function": {"name": "replace_run",
              "arguments": json.dumps({"scene_id": "work", "booking_reference": ref})}}]
    assert scope_target(calls, "明天下午六点再运行交班", SCENES, JOBS, None) is None


def test_multiple_existing_jobs_are_resolved_from_the_scoped_directory():
    import json
    from scene_booking_scope import scope_target
    raw = "把昨天新建的那一笔交班改到明天下午六点"
    jobs = [*JOBS, {**JOBS[0], "id": "B", "local_time": "2029-02-01T14:00"}]
    def call(name, **args):
        return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
    first = call("replace_run", scene_id="work", booking_reference="昨天新建的那一笔")
    assert scope_target(first, raw, SCENES, jobs, lambda *_: call("identify", booking_id="B")) == ("move_booking", "B")
    assert scope_target(first, raw, SCENES, jobs, lambda *_: call("identify", booking_id="other")) is None

def test_review_cannot_rewrite_the_business_or_accept_with_parameters():
    import json
    from scene_booking_mentor_time import review_time_proposal
    proposal = ("cronjob_update", {"cron_id": "A", "trigger": "date:2029-01-01T10:00:00+00:00"})
    for name, args, want in [("accept", {}, proposal), ("accept", {"scene_id": "x"}, None),
                              ("move_booking", {}, None), ("handoff", {}, None)]:
        def chat(msg, tools):
            assert JOBS[0]["local_time"] in msg[0]["content"] and SCENES[0]["name"] in msg[0]["content"]
            return [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        assert review_time_proposal("下午六点", pending("move_booking", "A"), proposal,
                                    NOW, SCENES, JOBS, chat) == want

def test_weekday_with_past_and_future_interpretation_keeps_the_next_occurrence():
    from scene_booking_scope import dated_times
    tuesday = datetime.fromisoformat("2028-09-12T11:45:00+08:00")
    assert dated_times("周三下午三点再安排一场。", tuesday) == ("2028-09-13T15:00",)
    assert dated_times("周三三点再安排一场。", tuesday) == ("2028-09-13T03:00", "2028-09-13T15:00")
    assert dated_times("上周三下午三点。", tuesday) == ()
