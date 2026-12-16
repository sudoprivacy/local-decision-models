from copy import deepcopy
from functools import partial
from unittest.mock import Mock

import pytest

from audit_lamp_coverage import speech
from home_lamp_coverage import complete_group_specs, review_group, single_coverage
from home_room_selection import select_power_group, verify_single_lamp_scope


NAMES = ["左侧灯", "右侧灯", "顶灯", "壁灯"]
ROOM = {"devices": [dict(label=str(i), product_type=3, display_name=n)
                    for i, n in enumerate(NAMES)]}
TEXT = "  左侧灯与壁灯请关了  "
MEMBERS = ["turn_off", "preserve", "preserve", "turn_off"]


@pytest.mark.parametrize("via_single", [False, True])
@pytest.mark.parametrize("bad", [None, 0, 1, 2])
def test_same_power_group_review_for_direct_and_recovered_groups(via_single, bad):
    def votes(specs, role):
        assert len(specs) == 3 and role == "default"
        assert all(s["员工原话"] == TEXT for s, _, _ in specs)
        assert specs[0][0]["准备立即执行"] == {"关闭": [NAMES[0], NAMES[3]], "不动": NAMES[1:3]}
        assert specs[1][0]["房间每盏灯的拟执行动作"] == {
            "左侧灯": "关闭", "右侧灯": "保持不变", "顶灯": "保持不变", "壁灯": "关闭"}
        assert specs[2][0]["统一动作"] == "关闭"
        return iter("different" if i == bad else "exact" for i in range(3)), 9

    def choose(state, question, options):
        assert state["员工原话"] == TEXT and "lamp" in options
        return "lamp", 2

    def members(text, roster):
        assert text == TEXT and roster == NAMES
        return MEMBERS, 5

    callback = partial(review_group, option_votes=votes)
    if via_single:
        reply = verify_single_lamp_scope(TEXT, ROOM, choose, members, "3", "turn_off", 0,
                                         review_group=callback)
    else:
        reply = select_power_group(TEXT, ROOM, choose, member_batch=members, use_member_direction=True,
                                   review_group=callback)
    assert reply["inference_ms"] == 16
    if bad is None:
        assert reply["action"] == "turn_off" and reply["members"] == ["0", "3"]
    else:
        assert reply["action"] == "clarify" and "members" not in reply


def test_wrong_roster_or_repeated_name_cannot_be_reviewed():
    state = {"员工原话": TEXT, "将被操作的全部设备": NAMES[:2]}
    with pytest.raises(ValueError):
        review_group(TEXT, state, "turn_off", NAMES, None)
    with pytest.raises(ValueError):
        complete_group_specs(TEXT, dict(state, 其余会保持原状的灯=[NAMES[0]]), "turn_on")
    with pytest.raises(ValueError):
        complete_group_specs(TEXT.strip(), state, "turn_off")
    with pytest.raises(ValueError):
        complete_group_specs(TEXT, state, "other")


@pytest.mark.parametrize("answers", [[], ["exact"], ["different", "other"], ["exact"] * 3])
def test_invalid_votes_raise(answers):
    mock = Mock(return_value=(iter(answers), 3))
    with pytest.raises(ValueError):
        single_coverage(TEXT, ROOM, {"action": "turn_on", "target": "0"}, mock)


@pytest.mark.parametrize("answers", [("exact", "exact"), ("other", "exact"), ("exact", "other"),
                                      ("passive", "other")])
def test_single_lamp_review_preserves_only_complete_action(answers):
    msg = "  壁灯开到暖光，遮光帘也关了  "
    proposal = dict(mode="advice", model="home-decision-9b", observed_at="now", executed=False, target="3",
                    action="warmer", same_lamp_open=True, room_kelvin={"goal": 3000}, inference_ms=12)
    before = deepcopy(proposal)

    def batch(specs, role):
        assert role == "default"
        assert all(x[0]["员工原话"] == msg for x in specs)
        assert specs[1][0]["这次只处理"] == NAMES[-1]
        assert specs[1][0]["准备执行"] == "打开电源并调暖"
        return iter(answers), 8

    result = single_coverage(msg, ROOM, proposal, batch)
    assert proposal == before
    if answers == ("exact", "exact"):
        assert result == {**proposal, "inference_ms": 20}
    else:
        assert result == dict(mode="advice", model="home-decision-9b", observed_at="now", executed=False,
                              target=None, action="clarify", inference_ms=20)


@pytest.mark.parametrize(("op", "target"), [("read", "3"), ("keep", "0"), ("position", "curtain"),
                                          ("turn_on", "group"), ("run_scene", "scene")])
def test_other_actions_are_outside_single_lamp_review(op, target):
    before = dict(action=op, target=target)
    assert single_coverage(TEXT, ROOM, before, None) is before


def test_held_out_turns_are_distinct_and_cover_each_lamp_in_both_directions():
    cases = list(speech(NAMES))
    assert len(cases) == len({c[1] for c in cases}) == 64
    for action in ["turn_on", "turn_off"]:
        for a in NAMES:
            assert sum(op == action and ids == (a,) for _, _, op, ids in cases) == 1
    assert sum(not ids and not op for _, _, op, ids in cases) == 48


def test_single_member_product_group_requires_clarification_without_dispatch():
    mock = Mock(side_effect=AssertionError("No complete group to validate"))
    reply = select_power_group(
        "开一盏灯再拉帘子", ROOM, mock, device_class="lamp", use_member_direction=True,
        member_batch=lambda *_: (["turn_on", "preserve", "preserve", "preserve"], 13),
        review_group=mock,
    )
    assert reply == {"target": "clarify", "action": "clarify", "inference_ms": 13}
    mock.assert_not_called()
