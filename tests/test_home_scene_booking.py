import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_scene_booking import booking_questions, calendar_choices, cron_arguments, resolve_booking
from summarize_home_scene_booking import summarize

SCENES = [{"id": "quiet", "name": "静音", "description": "已登记的阅读设置"}]
NOW = datetime(2026, 12, 30, 16, tzinfo=timezone.utc)
VOTES = dict(
    intent="create", scene="quiet", day="2026-12-31", hour=12, period="am", minute_tens=0, minute_units=5
)


def test_passes_unmodified_utterance_and_site_reference_to_every_model_question():
    original = "  明天凌晨零点零五运行静音，别开窗帘。 "
    fields = booking_questions(original, SCENES, NOW)
    for state, _, _ in fields.values():
        assert state["员工原话"] == original
        assert state["当地参考时刻"] == NOW.isoformat()
    assert "2027-01-06" in fields["day"][2]


@pytest.mark.parametrize(
    ("period", "hour", "result"),
    [("am", 12, "00:05"), ("pm", 12, "12:05"), ("am", 6, "06:05"), ("pm", 6, "18:05")],
)
def test_clock_converts_using_model_fields(period, hour, result):
    assert resolve_booking(dict(VOTES, period=period, hour=hour), SCENES, NOW) == {
        "action": "propose",
        "scene": "quiet",
        "at": f"2026-12-31T{result}:00+00:00",
    }


@pytest.mark.parametrize(
    ("values", "field"),
    [
        ({"period": None}, "period"),
        ({"scene": "unknown"}, "scene"),
        ({"minute_units": True}, "minute"),
        ({"minute_tens": 6}, "minute"),
        ({"day": "2027-01-07"}, "day"),
        ({"day": None}, "day"),
        ({"day": "2026-12-30"}, "time"),
        ({"hour": 13}, "hour"),
    ],
)
def test_incomplete_or_outdated_fields_never_become_a_trigger(values, field):
    assert resolve_booking(dict(VOTES, **values), SCENES, NOW) == {"action": "clarify", "field": field}


@pytest.mark.parametrize("choice", ["repeat", "change", "cancel", "other", None])
def test_other_intents_do_not_create_once(choice):
    assert resolve_booking(dict(intent=choice), SCENES, NOW) == {"action": "delegate"}


@pytest.mark.parametrize(("day", "hour"), [("2026-03-08", 2), ("2026-11-01", 1)])
def test_skipped_and_repeated_local_times_require_clarification(day, hour):
    zone = ZoneInfo("America/New_York")
    reference = datetime.fromisoformat(day).replace(tzinfo=zone)
    assert resolve_booking(dict(VOTES, day=day, hour=hour), SCENES, reference) == {
        "action": "clarify",
        "field": "time",
    }
    _, proposals = calendar_choices(
        "预约", SCENES, [{"text": "时刻", "times": [f"{day}T{hour:02}:05"]}], reference
    )
    assert not proposals


def test_calendar_keeps_both_possible_half_days_and_original_question():
    text = "  明天六点再运行静音  "
    times = ["2026-12-30T14:00", "2026-12-31T06:00", "2026-12-31T18:00", "2026-12-31T18:00"]
    (state, _, options), proposals = calendar_choices(
        text, SCENES, [{"text": "明天六点", "times": times}], NOW
    )
    assert state["员工原话"] == text
    assert state["日历识别到的原文片段"] == ["明天六点"]
    assert set(proposals) == {("quiet", f"2026-12-31T{hour}:00:00+00:00") for hour in ("06", "18")}
    assert set(options) == {"delegate", "clarify", *proposals}


def test_empty_calendar_keeps_clarification_and_non_booking_choices():
    (_, _, options), proposals = calendar_choices("给我解释怎么预约", SCENES, [], NOW)
    assert not proposals and set(options) == {"delegate", "clarify"}


def test_cron_arguments_use_only_offered_scene_and_time_in_employee_context():
    _, proposals = calendar_choices(
        "新建预约", SCENES, [{"text": "明天", "times": ["2026-12-31T18:00"]}], NOW
    )
    (decision,) = proposals.values()
    args = cron_arguments(decision, proposals, SCENES, NOW)
    assert args == {
        "trigger": "date:2026-12-31T18:00:00+00:00",
        "name": "静音",
        "prompt": "现在运行已登记的「静音」场景。",
        "task_type": "agent",
        "fresh_thread": False,
    }
    assert cron_arguments({"action": "clarify"}, proposals, SCENES, NOW) is None
    with pytest.raises(ValueError):
        cron_arguments({**decision, "at": "2027-01-01T06:00:00+00:00"}, proposals, SCENES, NOW)
    with pytest.raises(ValueError):
        cron_arguments(decision, proposals, [], NOW)
    with pytest.raises(ValueError):
        cron_arguments(decision, proposals, SCENES, datetime.fromisoformat(decision["at"]))


def test_scoring_requires_both_orders_and_a_positive_review_for_the_same_proposal():
    proposal = {"action": "propose", "scene": "quiet", "at": "2026-12-31T18:00:00+00:00"}
    cases = [{"id": 1, "expected": proposal}, {"id": 2, "expected": {"action": "delegate"}}]
    yes = {"decision": proposal, "verified": True, "ms": 11}
    rows = [
        {"id": 1, "forward": yes, "reverse": {**yes, "verified": False}},
        {"id": 2, "forward": yes, "reverse": yes},
    ]
    result = summarize(cases, rows)
    assert result["forward"]["exact"] == 1
    assert result["agreement_verified"]["exact"] == 0
    assert result["agreement_verified"]["false_bookings_delegate"] == 1
    with pytest.raises(ValueError):
        summarize(cases, [rows[0], rows[0]])
