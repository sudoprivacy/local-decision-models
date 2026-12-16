"""A single lamp's scope, direction and opening checks must refer to the same request."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from home_decision_provider import Scorer
from home_room_brightness import SingleLampReview, power_on_questions


def sample(power=False):
    return {
        "observed_at": "2026-12-16T00:00:00+00:00",
        "devices": [
            {"label": label, "display_name": name, "product_type": 3, "online": True,
             "state": {"power": power, "brightness_percent": 50, "color_temperature_kelvin": 4000}}
            for label, name in (("A", "顶灯"), ("B", "落地灯"), ("C", "壁灯"))
        ],
        "completed_power_changes": [], "latest_change": None,
        "brightness_request": {"step_pp": 10, "amounts": []},
        "lamp_kelvin_choices": {},
    }


def model(action):
    scorer = object.__new__(Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, purpose_adapter="purpose",
                                  ground_room_panel=True, member_adapter="member", relation_members=True,
                                  review_single_lamp=True, defer_lamp_reference=True)
    scorer.choose = Mock(side_effect=[("operate", 1), (False, 2), ("B", 3), (action, 4)])
    return scorer


@pytest.mark.parametrize("direction,scope,forward,reverse,expected", [
    ("turn_on", "power", "power", "power", "turn_on"),
    ("turn_on", "power", "other", "power", "clarify"),
    ("turn_on", "power", "power", "other", "clarify"),
    ("turn_on", "brightness", "power", "power", "clarify"),
    ("turn_on", "tone", "power", "power", "clarify"),
    ("turn_on", "other", "power", "power", "clarify"),
    ("turn_off", "power", "power", "power", "clarify"),
    ("unclear", "power", "power", "power", "clarify"),
])
def test_raw_request_reaches_all_checks_and_cost_is_counted_once(direction, scope, forward, reverse, expected):
    scorer = model("turn_on")
    raw = "  把落地灯点亮一下。  "
    scorer.option_votes = Mock(side_effect=[
        (iter(["only"]), 5), (iter([("落地灯",)]), 6), (iter([direction, scope, forward, reverse]), 7),
    ])
    answer = scorer.observed_room(raw, sample())
    assert answer["action"] == expected and answer["executed"] is False
    if expected == "turn_on":
        assert answer["target"] == "B"
    assert answer["inference_ms"] == 28
    assert scorer.choose.call_count == 4
    calls = scorer.option_votes.call_args_list
    assert [c.args[1] for c in calls] == ["member", "member", "default"]
    assert all(state["员工原话"] == raw for c in calls for state, _, _ in c.args[0])
    first, independent, normal, reversed_order = calls[-1].args[0]
    assert first[0]["选中灯具"] == "落地灯"
    assert independent[0] == {"员工原话": raw}
    assert (normal, reversed_order) == power_on_questions(raw)
    assert list(normal[2].items()) == list(reversed(reversed_order[2].items()))


def test_members_must_agree_on_the_selected_lamp_before_power_can_proceed():
    scorer = model("turn_on")
    scorer.option_votes = Mock(side_effect=[
        (iter(["only"]), 5), (iter([("壁灯",)]), 6), (iter(["turn_on", "power", "power", "power"]), 7),
    ])
    assert scorer.observed_room("请开灯", sample())["action"] == "clarify"


@pytest.mark.parametrize("change", ["other_name", "other_task", "other_order", "repeated"])
def test_opening_checks_are_not_transferable(change):
    batch = Mock(side_effect=[(iter(["turn_on", "power", "power", "power"]), 5),
                              (iter(["other", "other"]), 3)])
    review = SingleLampReview("原话", sample()["devices"], batch)
    assert review.power("原话", "落地灯") == ("turn_on", 5)
    pair = review.power_pair("A" if change == "other_name" else "B")
    questions = power_on_questions("原话")
    if change in ("other_task", "other_order"):
        changed = questions[::-1] if change == "other_order" else power_on_questions("另一句")
        with pytest.raises(ValueError, match="changed"):
            pair(*changed)
    if change == "repeated":
        result, cost = pair(*questions)
        assert list(result) == ["power", "power"] and cost == 0
    votes, cost = pair(*questions)
    assert list(votes) == ["other", "other"] and cost == 3


@pytest.mark.parametrize("change", ["offline", "wrong_name", "duplicate", "unknown_power", "other_text"])
def test_unknown_target_or_observation_fails_before_scoring(change):
    lamps = sample()["devices"]
    if change == "offline":
        lamps[1]["online"] = False
    if change == "unknown_power":
        lamps[1]["state"]["power"] = 0
    if change == "duplicate":
        lamps[0]["display_name"] = "落地灯"
    review = SingleLampReview("当轮原话", lamps, Mock(side_effect=AssertionError))
    answer = review.power("其他原话" if change == "other_text" else "当轮原话",
                          "未知" if change == "wrong_name" else "落地灯")
    assert answer == ("unclear", 0)


@pytest.mark.parametrize("operation,scope,expected", [
    ("cooler", "tone", "cooler"), ("cooler", "brightness", "clarify"),
    ("other", "tone", "clarify"), ("warmer", "tone", "clarify"),
])
def test_relative_tone_review_cannot_create_a_numeric_temperature(operation, scope, expected):
    raw = "  这次需要改动灯光。 "
    scorer = model("cooler")
    scorer.option_votes = Mock(return_value=(iter([operation, scope]), 12))
    answer = scorer.observed_room(raw, sample(True))
    assert answer["action"] == expected and answer["inference_ms"] == 22
    assert answer["target"] == ("B" if expected == "cooler" else None)
    assert "room_kelvin" not in answer and "room_brightness" not in answer
    questions, role = scorer.option_votes.call_args.args
    assert role == "default" and all(row[0]["员工原话"] == raw for row in questions)
