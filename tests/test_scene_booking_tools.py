"""The extra model decision must not turn a non-create or an uncertain result into a booking."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_scene_booking_tools import summarize
from eval_scene_booking_tool import tool_question


def fixtures():
    proposal = {"action": "propose", "scene": "quiet", "at": "2027-05-01T10:00:00+00:00"}
    case = {"id": "a", "expected": {"action": "delegate"}, "scenes": [], "text": "改期"}
    operation = {"forward": {"action": "update"}, "reverse": {"action": "update"}}
    yes = {"decision": proposal, "verified": True}
    return ([case], [{"id": "a", "action": "future_rule"}],
            [{"id": "a", "forward": yes, "reverse": yes}], [case], [{"id": "a", **operation}])


def test_edit_surviving_the_calendar_is_not_registered_as_a_new_job():
    result = summarize(*fixtures())
    assert result["room_then_calendar"]["delegate/wrong"] == 1
    assert result["with_tool_selection"]["delegate/withheld"] == 1


@pytest.mark.parametrize("stage", ["room", "review", "order", "operation"])
def test_every_required_model_result_must_still_admit_an_explicit_request(stage):
    cases, routes, calendar, tool_cases, tools = fixtures()
    cases[0]["expected"] = calendar[0]["forward"]["decision"]
    tools[0].update(forward={"action": "create"}, reverse={"action": "create"})
    assert summarize(cases, routes, calendar, tool_cases, tools)["with_tool_selection"]["propose/exact"] == 1
    if stage == "room":
        routes[0]["action"] = "text_request"
    elif stage == "review":
        calendar[0]["reverse"] = {**calendar[0]["reverse"], "verified": False}
    elif stage == "order":
        calendar[0]["reverse"] = {**calendar[0]["reverse"], "decision": {"action": "clarify"}}
    else:
        tools[0]["reverse"]["action"] = "update"
    assert summarize(cases, routes, calendar, tool_cases, tools)["with_tool_selection"]["propose/withheld"] == 1


def test_original_text_and_scene_catalog_must_match_across_runs():
    cases, routes, calendar, tool_cases, tools = fixtures()
    with pytest.raises(ValueError):
        summarize(cases, routes, calendar, [{**tool_cases[0], "text": "different"}], tools)
    with pytest.raises(ValueError):
        summarize(cases, routes, calendar, tool_cases, tools + tools)
    state, _, options = tool_question({"text": " 场景呢？ ", "scenes": [{"name": "迎宾"}], "tool": "other"})
    assert state == {"员工原话": " 场景呢？ ", "可用场景": ["迎宾"]}
    assert {"create", "update", "cancel", "other"} <= options.keys()
