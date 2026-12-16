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
        (iter(["only", ("落地灯",), ("落地灯",)]), 8), (iter([direction, scope, forward, reverse]), 7),
    ])
    answer = scorer.observed_room(raw, sample())
    assert answer["action"] == expected and answer["executed"] is False
    if expected == "turn_on":
        assert answer["target"] == "B"
    assert answer["inference_ms"] == 25
    assert scorer.choose.call_count == 4
    calls = scorer.option_votes.call_args_list
    assert [c.args[1] for c in calls] == ["member", "default"]
    assert all(state["员工原话"] == raw for c in calls for state, _, _ in c.args[0])
    relation, direct, reverse_order = calls[0].args[0]
    assert set(relation[2]) == {"all", "only", "except", "none"}
    assert direct[0]["已登记灯具"] == list(reversed(reverse_order[0]["已登记灯具"]))
    assert direct[1] == reverse_order[1] and "不要选要求保持原状的灯" in direct[1]
    assert direct[2].keys() == reverse_order[2].keys()
    first, independent, normal, reversed_order = calls[-1].args[0]
    assert first[0]["选中灯具"] == "落地灯"
    assert independent[0] == {"员工原话": raw}
    assert (normal, reversed_order) == power_on_questions(raw)
    assert list(normal[2].items()) == list(reversed(reversed_order[2].items()))


@pytest.mark.parametrize("names", [("壁灯",), ("壁灯", "落地灯"), ("壁灯", "顶灯")])
@pytest.mark.parametrize("action", ["turn_on", "turn_off"])
def test_single_selection_never_becomes_a_different_lamp_or_a_group(names, action):
    scorer = model(action)
    scorer.choose = Mock(side_effect=[("operate", 1), (False, 2), ("B", 3), (action, 4), (action, 7)])
    scorer.option_votes = Mock(side_effect=[
        (iter(["only", names, names]), 8), (iter([action, "power", "power", "power"]), 7),
    ])
    raw = ("只开落地灯就行，壁灯保持原样" if action == "turn_on" else "只关落地灯，壁灯不动")
    result = scorer.observed_room(raw, sample(power=action == "turn_off"))
    assert result["action"] == "clarify" and result["target"] is None
    assert result["executed"] is False and "members" not in result
    assert result["request_purpose"] == "operate"
    assert result["inference_ms"] == (25 if len(names) == 1 else 18)
    assert scorer.choose.call_count == 4


@pytest.mark.parametrize("other", [("壁灯",), ("落地灯", "顶灯"), ()])
def test_order_dependent_single_scope_stops_before_direction(other):
    scorer = model("turn_on")
    scorer.option_votes = Mock(side_effect=[(iter(["only", ("落地灯",), other]), 8)])
    result = scorer.observed_room("落地灯打开，壁灯和顶灯别动", sample())
    assert result["action"] == "clarify" and result["target"] is None
    assert result["executed"] is False and result["inference_ms"] == 18
    assert result["request_purpose"] == "operate"
    assert scorer.choose.call_count == 4 and scorer.option_votes.call_count == 1


@pytest.mark.parametrize("relation", ["except", "all", "none"])
def test_speculative_members_cannot_change_other_relations(relation):
    def votes():
        yield relation
        raise AssertionError("Unexpected inclusion vote")

    scorer = model("turn_on")
    scorer.option_votes = Mock(side_effect=[
        (votes(), 8), (iter([("顶灯",), ("顶灯",)]), 6),
    ])
    result = scorer.observed_room("除顶灯外都打开", sample())
    assert result["action"] == "clarify" and result["target"] is None
    assert result["executed"] is False and result["inference_ms"] == (24 if relation == "except" else 18)
    assert scorer.option_votes.call_count == (2 if relation == "except" else 1)
    if relation == "except":
        specs, role = scorer.option_votes.call_args.args
        assert role == "member" and len(specs) == 2
        assert all("保持原状的灯也算点名" in spec[1] for spec in specs)


def test_explicit_group_selection_still_uses_full_group_review():
    scorer = model("turn_off")
    scorer.choose = Mock(side_effect=[("operate", 1), (True, 2), ("lamp", 3), ("turn_off", 4), ("exact", 5)])
    scorer.option_votes = Mock(side_effect=[(iter(["only"]), 6), (iter([("壁灯", "落地灯")]), 7)])
    result = scorer.observed_room("落地灯和壁灯一起关掉", sample(power=True))
    assert result["target"] == "group" and result["action"] == "turn_off"
    assert result["members"] == ["B", "C"] and result["executed"] is False
    assert result["inference_ms"] == 28
    assert "exact" in scorer.choose.call_args.args[-1]


def test_members_must_agree_on_the_selected_lamp_before_power_can_proceed():
    scorer = model("turn_on")
    scorer.option_votes = Mock(side_effect=[
        (iter(["only", ("壁灯",), ("壁灯",)]), 8), (iter(["turn_on", "power", "power", "power"]), 7),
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
