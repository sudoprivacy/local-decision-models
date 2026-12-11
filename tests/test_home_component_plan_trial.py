import pytest

from home_component_plan_trial import component_plan, component_questions


ROOM = [{"display_name": "桌边", "product_type": 3, "state": {"power": False}},
        {"display_name": "窗边", "product_type": 6, "state": {"position_percent": 30}}]


class Votes:
    def __init__(self, purpose, choices):
        self.purpose = purpose
        self.choices = choices
        self.calls = []

    def option_votes(self, specs, role):
        self.calls.append((specs, role))
        return iter([self.purpose] if role == "purpose" else self.choices), 9


def test_training_and_scoring_preserve_the_original_request_and_device_order():
    raw = "请关灯，帘子同时拉开。"
    model = Votes("operate", ["covered", "off", "open"])
    plan, elapsed, *_ = component_plan(model, raw, ROOM, reverse=True)
    assert plan == ["off", "open"] and elapsed == 18
    specs, role = model.calls[-1]
    assert role == "default" and specs == component_questions(raw, ROOM, reverse=True)
    assert all(state["员工原话"] == raw for state, _, _ in specs)
    assert [s["本项设备"] for s, _, _ in specs[1:]] == ["桌边", "窗边"]
    assert list(specs[-1][2]) == ["keep", "close", "open"]


@pytest.mark.parametrize("votes", [["other", "off", "open"], ["covered", "off"], ["covered", "open", "off"]])
def test_a_partial_or_invalid_plan_is_never_considered_complete(votes):
    assert component_plan(Votes("operate", votes), "灯和帘子都处理一下", ROOM)[0] == "other"


def test_passive_intent_and_ambiguous_inventory():
    model = Votes("help", [])
    assert component_plan(model, "如何关灯？", ROOM)[0] == ["keep", "keep"]
    assert len(model.calls) == 1
    with pytest.raises(ValueError):
        component_questions("开灯", [ROOM[0], ROOM[0]])
