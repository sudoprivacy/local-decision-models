import pytest

from home_room_selection import select_power_group


def device(label, kind, alias=None):
    return {"label": label, "product_type": kind, **({"display_name": alias} if alias else {})}


def test_single_registered_group_still_requires_a_model_scope_decision():
    raw = "  走廊那几只都切断。  "
    room = {"devices": [device("面板一", 13), device("面板二", 13)]}

    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "lamp" in options:
            return "panel", 1
        assert set(options) == {"全部开关面板", "clarify"}
        return "clarify", 8

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 9}


@pytest.mark.parametrize("group,targets", [("全部灯具", ["灯甲", "灯乙", "灯丙"]), ("全部灯带", ["灯甲", "灯乙"]),
                                        ("全部壁灯", ["灯丙"])])
def test_model_can_select_any_registered_group_from_unchanged_input(group, targets):
    raw = "把刚才说的那一类都关了。"
    room = {"devices": [device("灯甲", 3, "灯带1"), device("灯乙", 3, "灯带2"), device("灯丙", 3, "壁灯")]}
    calls = []

    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "lamp" in options:
            return "lamp", 1
        calls.append(options)
        if len(calls) == 1:
            assert set(options) == {"全部灯具", "全部灯带", "全部壁灯", "clarify"}
            return group, 4
        if len(calls) == 2:
            assert "different" in options and "except" in options
            return "exact", 2
        return "turn_off", 5

    assert select_power_group(raw, room, choose) == {"target": "group", "action": "turn_off", "group": group,
                                                     "members": targets, "inference_ms": 12}

@pytest.mark.parametrize("verdict", ["different", "except", "unknown"])
def test_model_rejects_inexact_member_set_before_action_scoring(verdict):
    raw = "楼梯旁边那盏留着，其余都关了"
    room = {"devices": [device("灯甲", 3), device("灯乙", 3)]}
    votes = iter([("lamp", 1), ("全部灯具", 4), (verdict, 3)])

    def choose(state, question, options):
        assert state["员工原话"] == raw
        answer, elapsed = next(votes)
        assert answer in options
        return answer, elapsed

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 8}

@pytest.mark.parametrize("absent", ["lamp", "relay", "unspecified"])
def test_unavailable_device_class_cannot_fall_through_to_the_only_room_group(absent):
    raw = "一并打开它们。"
    room = {"devices": [device("面板一", 13), device("面板二", 13)]}

    def choose(state, question, options):
        assert state == {"员工原话": raw}
        assert set(options) == {"lamp", "panel", "relay", "unspecified", "other"}
        return absent, 2

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 2}


def test_model_can_select_registered_lamps_outside_a_preserved_family():
    raw = "让画灯照旧，别的灯都关了"
    room = {"devices": [device("灯甲", 3, "画灯1"), device("灯乙", 3, "画灯2"),
                        device("灯丙", 3, "吸顶灯"), device("灯丁", 3, "柜灯")]}
    stages = iter(["lamp", "灯具保留：画灯", "exact", "turn_off"])
    def choose(state, question, options):
        assert state["员工原话"] == raw
        answer = next(stages)
        assert answer in options
        if answer == "灯具保留：画灯":
            assert state["登记分组及每组完整成员"][answer] == ["吸顶灯", "柜灯"]
        return answer, 1

    result = select_power_group(raw, room, choose)
    assert result["members"] == ["灯丙", "灯丁"]
    assert result["action"] == "turn_off"


def test_maximum_inventory_stays_within_model_candidate_limit():
    suffixes = "甲乙丙丁戊己庚辛壬癸子丑寅"
    room = {"devices": [device(f"灯-{c}", 3, f"灯{c}") for c in suffixes]}
    votes = iter(["lamp", "exclude", "灯具保留：灯辛", "exact", "turn_on"])
    def choose(state, question, options):
        assert len(options) <= 16
        answer = next(votes)
        assert answer in options
        return answer, 1
    result = select_power_group("灯辛不动，其他灯都亮着", room, choose)
    assert result["members"] == [f"灯-{c}" for c in suffixes if c != "辛"]


@pytest.mark.parametrize(("votes", "group_action", "expected"), [
    (["turn_off", "turn_off", "preserve", "turn_off"], "turn_off", "灯具保留：壁灯"),
    (["turn_off", "turn_on", "preserve", "turn_off"], None, None),
    (["unclear"], None, None),
    (["preserve"] * 4, None, None),
    (["turn_off", "turn_off", "preserve", "turn_off"], "turn_on", None),
])
def test_lamp_members_conserve_the_original_request_and_direction(votes, group_action, expected):
    from collections import deque

    raw = "  留下壁灯，其他照明都关了。 "
    aliases = ["灯带1", "灯带2", "壁灯", "射灯"]
    room = {"devices": [device("灯" + str(i), 3, name) for i, name in enumerate(aliases)]}
    todo = deque(votes)
    seen = []
    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "lamp" in options:
            return "lamp", 1
        if "preserve" in options:
            seen.append(state["正在核对的这一盏灯"])
            assert state["房间灯具名称"] == aliases
            return todo.popleft(), 1
        assert group_action is not None
        if "exact" in options:
            return "exact", 1
        return group_action, 1

    out = select_power_group(raw, room, choose, lamp_members=True)
    assert not todo and seen == aliases[:len(votes)]
    if expected:
        assert out == {"target": "group", "action": group_action, "group": expected,
                       "members": ["灯0", "灯1", "灯3"], "inference_ms": 7}
    else:
        assert out["action"] == "clarify" and "members" not in out


@pytest.mark.parametrize(("verdict", "expected"), [("single", "turn_on"), ("unclear", "clarify"), ("group", "turn_on")])
def test_power_scope_checked_against_current_lamp_members(verdict, expected):
    from home_room_selection import select_room_action

    raw = "  该亮的都亮起来。 "
    lamps = [dict(device("甲灯", 3, "壁灯"), online=True, state={"power": False}),
             dict(device("乙灯", 3, "射灯"), online=True, state={"power": False})]
    snapshot = {"devices": lamps, "observed_at": "2026-12-10T00:00:00+00:00"}
    def choose(state, question, options):
        if True in options:
            return False, 1
        if "甲灯" in options:
            return "甲灯", 1
        if "single" in options:
            assert state == {"员工原话":raw, "只准备操作这一盏":"壁灯", "房间里的灯":["壁灯","射灯"]}
            return verdict, 1
        if "lamp" in options:
            return "lamp", 1
        if "exact" in options:
            return "exact", 1
        assert "turn_on" in options
        return "turn_on", 1
    r = select_room_action(raw, snapshot, choose, include_inventory=False, include_groups=True, lamp_members=True)
    assert r["action"] == expected
    if verdict == "group":
        assert r["target"] == "group" and r["members"] == ["甲灯", "乙灯"]
    if verdict == "single":
        assert r["target"] == "甲灯"
