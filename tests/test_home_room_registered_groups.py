import pytest

from home_room_selection import select_power_group


def device(label, kind, alias=None):
    return {"label": label, "product_type": kind, **({"display_name": alias} if alias else {})}


def test_single_registered_group_still_requires_a_model_scope_decision():
    raw = "  走廊那几只都切断。  "
    room = {"devices": [device("面板一", 13), device("面板二", 13)]}

    def choose(state, question, options):
        assert state["员工原话"] == raw
        assert set(options) == {"全部开关面板", "clarify"}
        return "clarify", 8

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 8}


@pytest.mark.parametrize("group,targets", [("全部灯具", ["灯甲", "灯乙", "灯丙"]), ("全部灯带", ["灯甲", "灯乙"]),
                                        ("全部壁灯", ["灯丙"])])
def test_model_can_select_any_registered_group_from_unchanged_input(group, targets):
    raw = "把刚才说的那一类都关了。"
    room = {"devices": [device("灯甲", 3, "灯带1"), device("灯乙", 3, "灯带2"), device("灯丙", 3, "壁灯")]}
    calls = []

    def choose(state, question, options):
        assert state["员工原话"] == raw
        calls.append(options)
        if len(calls) == 1:
            assert set(options) == {"全部灯具", "全部灯带", "全部壁灯", "clarify"}
            return group, 4
        if len(calls) == 2:
            assert "different" in options and "except" in options
            return "exact", 2
        return "turn_off", 5

    assert select_power_group(raw, room, choose) == {"target": "group", "action": "turn_off", "group": group,
                                                     "members": targets, "inference_ms": 11}

@pytest.mark.parametrize("verdict", ["different", "except", "unknown"])
def test_model_rejects_inexact_member_set_before_action_scoring(verdict):
    raw = "楼梯旁边那盏留着，其余都关了"
    room = {"devices": [device("灯甲", 3), device("灯乙", 3)]}
    votes = iter([("全部灯具", 4), (verdict, 3)])

    def choose(state, question, options):
        assert state["员工原话"] == raw
        answer, elapsed = next(votes)
        assert answer in options
        return answer, elapsed

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 7}
