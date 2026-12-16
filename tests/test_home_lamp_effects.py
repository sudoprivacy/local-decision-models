from copy import deepcopy
from unittest.mock import Mock

import pytest

from home_lamp_coverage import review_group, single_coverage

RAW = "  请给我把工作灯调到45%  "
ROW = dict(label="台灯甲", display_name="工作灯", product_type=3, online=True,
           state=dict(power=True, brightness_percent=70))
ROOM = {"devices": [ROW]}
ADVICE = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=33, observed_at="now",
              target="台灯甲", action="dim", room_brightness=dict(goal=45, before=70, mode="set", amount=45))


@pytest.mark.parametrize("bad", [None, 0, 1, 2])
def test_numeric_proposal_has_to_pass_each_question(bad):
    copy = deepcopy(ADVICE)

    def vote(specs, adapter):
        assert len(specs) == 3 and adapter == "default"
        assert all(s["员工原话"] == RAW for s, _, _ in specs)
        for state, _, _ in specs[1:]:
            assert state["这次只处理"] == "工作灯"
            assert state["当前状态"] == "已开，亮度70%"
            assert state["准备执行"] == "将亮度设为45%"
        return iter("other" if bad == k else "exact" for k in range(3)), 21

    answer = single_coverage(RAW, ROOM, copy, vote, review_effects=True)
    assert copy == ADVICE and answer["inference_ms"] == 54
    if bad is None:
        assert answer == {**ADVICE, "inference_ms": 54}
    else:
        assert answer["action"] == "clarify" and answer["target"] is None
        assert "room_brightness" not in answer


@pytest.mark.parametrize("field,value", [("goal", 84), ("before", 65), ("amount", 50), ("mode", "none")])
def test_mismatched_reading_or_goal_is_never_repaired_by_model(field, value):
    advice = deepcopy(ADVICE)
    advice["room_brightness"][field] = value
    vote = Mock(side_effect=AssertionError)
    answer = single_coverage(RAW, ROOM, advice, vote, review_effects=True)
    assert answer["action"] == "clarify" and "room_brightness" not in answer
    assert answer["inference_ms"] == 33


def test_power_check_includes_target_alias_and_actual_operation():
    advice = {k: v for k, v in ADVICE.items() if k != "room_brightness"}
    advice["action"] = "turn_off"
    room = dict(devices=[dict(ROW, demo_lamp=True)])

    def vote(specs, role):
        assert specs[2][0]["本次立即操作"] == {"工作灯（办公室演示灯）": "关闭电源"}
        return iter(["exact", "exact", "other"]), 23

    result = single_coverage("关演示灯", room, advice, vote, review_effects=True)
    assert result["action"] == "clarify" and result["target"] is None


@pytest.mark.parametrize("bad", [0, 1, 2, 3, None])
def test_group_requires_an_additional_whole_request_check(bad):
    text = "关两盏灯，窗帘也关上"
    proposal = {"员工原话": text, "将被操作的全部设备": ["左灯", "右灯"], "其余会保持原状的灯": ["吊灯"]}

    def vote(specs, role):
        assert len(specs) == 4
        assert specs[3][0] == {"员工原话": text}
        return iter("different" if bad == k else "exact" for k in range(4)), 36

    actual = review_group(text, proposal, "turn_off", ["左灯", "右灯", "吊灯"], vote, review_effects=True)
    assert actual == ("exact" if bad is None else "different", 36)
