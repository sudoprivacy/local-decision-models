from copy import deepcopy

import pytest

from audit_lamp_value_review import classify_one, measure
from home_lamp_effects import describe_goal, goal_specs, power_specs


RAW = "  请把台灯调成六成亮。  "
LAMP = dict(label="灯甲", display_name="台灯", product_type=3, online=True, demo_lamp=True,
            state=dict(power=True, brightness_percent=40, color_temperature_kelvin=3000))
PLAN = dict(target="灯甲", executed=False, mode="advice", action="brighten",
            room_brightness=dict(before=40, goal=60, mode="set", amount=60))


def test_stated_effect_and_prior_are_given_to_model_without_modifying_plan():
    original = deepcopy(PLAN)
    specs = goal_specs(RAW, LAMP, PLAN)
    assert all(s[0]["员工原话"] == RAW for s in specs)
    assert specs[1][0]["准备执行"] == "调亮"
    assert specs[2][0]["准备执行"] == "将亮度设为60%"
    assert specs[2][0]["当前状态"] == "已开，亮度40%"
    assert specs[2][0]["这次只处理"] == "台灯（办公室演示灯）"
    assert PLAN == original


@pytest.mark.parametrize("mode,change,goal,action", [
    ("down_by", 10, 30, "dim"), ("up_default", 20, 60, "brighten"),
    ("down_default", 60, 1, "dim"), ("up_by", 80, 100, "brighten"),
])
def test_relative_adjustment_includes_delta_and_clamped_goal(mode, change, goal, action):
    plan = dict(PLAN, action=action, room_brightness=dict(before=40, goal=goal, mode=mode, amount=change))
    _, effect = describe_goal(LAMP, plan)
    assert f"{change}个百分点" in effect and f"{goal}%" in effect
    assert ("按约定" in effect) == mode.endswith("_default")


def test_cold_lamp_requires_matching_power_step():
    row = dict(LAMP, state=dict(LAMP["state"], power=False))
    plan = dict(target="灯甲", action="cooler", executed=False, mode="advice",
                room_kelvin=dict(before=3000, goal=4500), same_lamp_open=True)
    with pytest.raises(ValueError):
        describe_goal(row, plan)
    plan["room_power_confirmation"] = dict(target="灯甲", before=False, action="turn_on")
    assert describe_goal(row, plan) == ("已关，色温3000K", "打开电源并将色温设为4500K")
    with pytest.raises(ValueError):
        describe_goal(LAMP, plan)


@pytest.mark.parametrize("patch", [
    {"action": "dim"}, {"executed": True}, {"mode": "practice"}, {"target": "灯乙"},
    {"room_kelvin": {}}, {"room_brightness": dict(before=10, goal=60, amount=60, mode="set")},
    {"room_brightness": dict(before=40, goal=60, amount=10, mode="up_by")},
    {"room_brightness": dict(before=40, goal=True, amount=60, mode="set")},
    {"room_brightness": dict(before=40, goal=60, amount=60, mode="bogus")},
])
def test_malformed_or_stale_goal_is_not_scored(patch):
    with pytest.raises(ValueError):
        describe_goal(LAMP, {**PLAN, **patch})


def test_questions_are_comparisons_only_and_limited_to_four_rows():
    seen = []

    def votes(items, role):
        assert role == "default" and len(items) <= 4
        assert all(x[0]["员工原话"] == RAW for x in items)
        seen.append(len(items))
        return iter("turn_on" if "turn_on" in opts else "exact" for _, _, opts in items), 9

    assert measure(RAW, LAMP, PLAN, votes) == ([True] * 5, 18)
    assert classify_one(RAW, LAMP, "turn_off", votes) == ([False, False] + [True] * 5, 18)
    assert seen == [4, 1, 4, 3]
    with pytest.raises(ValueError):
        measure(RAW, LAMP, PLAN, lambda *_: (iter([]), 1))
    with pytest.raises(ValueError):
        power_specs(RAW, LAMP, "brighten")
