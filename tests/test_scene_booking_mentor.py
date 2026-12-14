from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_booking_mentor import booking_tools, native_proposal, request_messages, reviewed_calls


NOW = datetime(2030, 5, 1, 10, tzinfo=timezone.utc)
SCENES = [{"id": "quiet", "name": "安静模式", "description": "测试场景"}]
JOBS = [{"id": "A", "scene_id": "quiet", "local_time": "2030-05-02T08:00"}]


def call(name, **args):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_model_review_cannot_introduce_or_replace_a_write():
    draft = [call("create_booking", scene_id="quiet", local_time="2030-05-02T08:00")]
    assert reviewed_calls(draft, [call("accept")]) == draft
    assert reviewed_calls(draft, [call("clarify", field="time")]) == [call("clarify", field="time")]
    for review in (None, [], [None], [call("accept", time="new")], [call("reject")],
                   [call("cancel_booking", booking_id="A")], [call("accept"), call("accept")]):
        assert reviewed_calls(draft, review) == []


@pytest.mark.parametrize(("raw", "clock", "clarify"), [
    ("明天六点执行。", "06:00", True), ("明天六点执行。", "18:00", True),
    ("明天 06:00 执行。", "06:00", False), ("明天下午六点执行。", "18:00", False),
    ("明天零点执行。", "00:00", False), ("明天十二点执行。", "12:00", True),
    ("下午六点。", "18:00", False), ("对，还是六点。", "18:00", True),
])
def test_numeric_clock_only_clarifies_unresolved_ampm(raw, clock, clarify):
    pytest.importorskip("recognizers_date_time")
    from scene_booking_clock import check_reviewed_clock

    draft = [call("create_booking", scene_id="quiet", local_time="2030-05-02T" + clock)]
    checked = check_reviewed_clock(draft, raw, NOW)
    assert checked == ([call("clarify", field="time")] if clarify else draft)


def test_preserve_employee_words_and_bind_native_create():
    raw = "  明天早晨八点运行安静模式。"
    messages = request_messages(raw, SCENES, JOBS, NOW)
    assert messages[-1] == {"role": "user", "content": raw}
    assert len(booking_tools()) == 5
    action, args = native_proposal([call("create_booking", scene_id="quiet", local_time="2030-05-02T08:00")],
                                   SCENES, JOBS, NOW)
    assert action == "cronjob_create"
    assert args == {"name": "安静模式", "task_type": "agent", "fresh_thread": False,
                    "trigger": "date:2030-05-02T08:00:00+00:00", "prompt": "现在运行已登记的「安静模式」场景。"}


@pytest.mark.parametrize("result", [
    [], [call("cancel_booking", booking_id="A")] * 2, [call("cancel_booking", booking_id="someone-elses")],
    [call("move_booking", booking_id="A", local_time="2030-05-01T09:00")],
    [call("create_booking", scene_id="unregistered", local_time="2030-05-02T08:00")],
    [call("create_booking", scene_id="quiet", local_time="2030-05-02T08:00", prompt="arbitrary")],
    [call("move_booking", booking_id="A", local_time="2030-5-2T8:00")], [call("run_now")],
])
def test_invalid_response_cannot_produce_native_arguments(result):
    with pytest.raises(ValueError):
        native_proposal(result, SCENES, JOBS, NOW)


def test_clarification_carries_only_the_unresolved_turn():
    messages = request_messages("下午", SCENES, JOBS, NOW, pending=("明天六点预约安静模式", "time"))
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert [m["content"] for m in messages if m["role"] == "user"] == ["明天六点预约安静模式", "下午"]
    with pytest.raises(ValueError):
        request_messages("下午", SCENES, JOBS, NOW, pending=("原话", "unrecognized"))


def test_update_cancel_and_nonwriting_decisions():
    assert native_proposal([call("move_booking", booking_id="A", local_time="2030-05-02T09:00")],
                           SCENES, JOBS, NOW) == ("cronjob_update", {"cron_id": "A", "trigger": "date:2030-05-02T09:00:00+00:00"})
    assert native_proposal([call("cancel_booking", booking_id="A")], SCENES, JOBS, NOW) == ("cronjob_delete", {"cron_id": "A"})
    assert native_proposal([call("clarify", field="time")], SCENES, JOBS, NOW) is None
    assert native_proposal([call("delegate")], SCENES, JOBS, NOW) is None
