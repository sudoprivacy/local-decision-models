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
