import pytest
from unittest.mock import Mock

import home_room_selection as selection
from home_lamp_power_intent import QUESTION


@pytest.mark.parametrize(("raw", "power", "intent", "fallback", "action"), [
    ("  只点亮青灯  ", False, "on", None, "turn_on"),
    ("青灯亮着就好", True, "on", None, "keep"),
    ("只关青灯，另一盏维持原样", True, "off", None, "turn_off"),
    ("我要青灯灭着", False, "off", None, "keep"),
    ("青灯调亮些", True, "other", "brighten", "brighten"),
    ("开青灯再放下窗帘", False, "other", "turn_on", "clarify"),
])
def test_semantic_power_with_legacy_parser_disabled(raw, power, intent, fallback, action, monkeypatch):
    def unexpected(*args):
        pytest.fail("Unexpected legacy power parser")
    monkeypatch.setattr(selection, "named_lamp_power_observation", unexpected)
    room = {"observed_at": "2026-12-12T07:00:00Z", "devices": [
        {"label": "L", "display_name": "青灯", "product_type": 3,
         "online": True, "state": {"power": power}},
    ]}
    votes = [("L", 4), (intent, 2)]
    if fallback:
        votes.append((fallback, 5))
    choose = Mock(side_effect=votes)
    decision = selection.select_room_action(raw, room, choose, include_inventory=False, panel_purpose="operate")
    state, prompt, options = choose.call_args_list[1].args
    assert state == {"用户原话": raw, "所选灯": "青灯", "当前电源": power}
    assert prompt == QUESTION and set(options) == {"on", "off", "other"}
    assert decision == {"target": "L", "action": action, "inference_ms": sum(cost for _, cost in votes)}
    assert choose.call_count == len(votes)
