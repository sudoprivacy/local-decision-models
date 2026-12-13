import sys
from pathlib import Path

import pytest


def test_both_room_scores_show_gateway_names_and_return_registered_labels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import ROOM_INVENTORY, select_room_action

    devices = [
        {"label": label, "product_type": 3, "online": True, "state": {"power": False}, **fields}
        for label, fields in [("A", {"display_name": "壁灯"}), ("B", {"display_name": "壁灯"}),
                              ("C", {"display_name": "C"}), ("D", {})]
    ]
    raw = "我指的是 B，目前是什么状态？"
    calls = []

    def choose(inputs, question, options):
        calls.append(options)
        assert inputs["用户原话"] == raw
        return ("B" if "B" in options else "read"), 1

    result = select_room_action(raw, {"observed_at": "2026-01-01T00:00:00Z", "devices": devices}, choose)
    assert result == {"target": "B", "action": "read", "inference_ms": 3}
    assert ROOM_INVENTORY in calls[0] and ROOM_INVENTORY not in calls[1]
    for options in calls[:2]:
        assert [options[label] for label in "ABCD"] == ["选择壁灯（A）", "选择壁灯（B）", "选择C", "选择D"]


def test_group_score_cannot_expand_one_addressed_contact(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_room_action

    snapshot = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": f"双路继电器{i}", "product_type": 7, "online": True,
         "state": {"channel_power": {"1": False, "2": True}}}
        for i in (1, 2)
    ]}
    text = "闭合办公室双路继电器1第1路触点"
    responses = iter([True, "双路继电器1", "双路继电器1", "close_contact"])

    def choose(inputs, question, options):
        assert inputs.get("用户原话", inputs.get("user_request")) == text
        choice = next(responses)
        assert choice in options
        return choice, 1

    assert select_room_action(text, snapshot, choose, include_groups=True) == {
        "target": "双路继电器1", "action": "close_contact", "inference_ms": 4,
    }


def test_room_inventory_scores_original_request_once_in_a_full_room(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import ROOM_INVENTORY, select_room_action

    labels = ["room", *(f"灯{i}" for i in range(1, 13))]
    snapshot = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": label, "product_type": 3, "online": False, "state": {}} for label in labels
    ]}
    utterance = "我刚到这里，给我介绍下装了些什么？"
    calls = []

    def choose(inputs, question, options):
        calls.append(question)
        assert inputs["用户原话"] == utterance
        assert set(options) == {*labels, ROOM_INVENTORY, None}
        assert len(options) <= 16
        return ROOM_INVENTORY, 7

    assert select_room_action(utterance, snapshot, choose) == {
        "target": "room", "action": "list_devices", "inference_ms": 7,
    }
    assert len(calls) == 1


@pytest.mark.parametrize(
    "text,target,online,channels,focused",
    [
        ("请断开办公室的开关面板1的第2路接点！", "开关面板1", True, {"1": False, "2": True}, True),
        ("闭合办公室双路继电器2第2路触点", "双路继电器2", True, {"1": True, "2": False}, True),
        ("明天断开办公室开关面板1第2路触点", "开关面板1", True, {"2": True}, False),
        ("断开办公室开关面板2第2路触点", "开关面板1", True, {"2": True}, False),
        ("闭合办公室双路继电器2第3路触点", "双路继电器2", True, {"3": False}, False),
        ("断开办公室开关面板1第2路触点", "开关面板1", True, {"1": True}, False),
        ("断开办公室开关面板1第2路触点", "开关面板1", True, {"2": None}, False),
        ("断开办公室开关面板1第2路触点", "开关面板1", False, {"2": True}, False),
    ],
)
def test_action_score_uses_only_a_known_explicit_contact(monkeypatch, text, target, online, channels, focused):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import OPERATIONS, SPECIAL, select_room_action

    kind = 7 if target.startswith("双路继电器") else 13
    device = {"label": target, "product_type": kind, "online": online, "state": {"channel_power": channels}}
    snapshot = {"observed_at": "2026-01-01T00:00:00Z", "devices": [device]}
    calls = []

    def choose(context, question, options):
        if ("room", "list_devices") in options:
            return None, 0
        calls.append((context, list(options)))
        return (target if len(calls) == 1 else "clarify"), 2

    result = select_room_action(text, snapshot, choose)
    assert result == {"action": "clarify", "target": target, "inference_ms": 4}
    assert len(calls) == 2 and calls[0][0]["用户原话"] == text
    context, options = calls[1]
    assert options == [*OPERATIONS[kind], "keep", *SPECIAL]
    if focused:
        assert context == {
            "user_request": text, "device": target, "channel": 2,
            "current_contact": "闭合" if channels["2"] else "断开",
        }
    else:
        assert context["用户原话"] == text and context["选中的设备"] == target
        assert target in context["设备"]


@pytest.mark.parametrize(
    "text,online,power,other_name,selected",
    [
        ("请关闭办公室的阅读灯！", True, True, "壁灯", "灯1"),
        ("打开阅读灯", True, False, "壁灯", "灯1"),
        ("明天关闭办公室阅读灯", True, True, "壁灯", "灯1"),
        ("关闭办公室阅读灯，打开壁灯", True, True, "壁灯", "灯1"),
        ("关闭办公室阅读灯", True, True, "阅读灯", "灯1"),
        ("关闭办公室阅读灯", True, True, "壁灯", "灯2"),
        ("关闭办公室阅读灯", False, True, "壁灯", "灯1"),
        ("关闭办公室阅读灯", True, None, "壁灯", "灯1"),
    ],
)
@pytest.mark.parametrize("module", ["home_room_selection", "home_room_selection_v3"])
def test_lamp_power_uses_whole_room_for_all_wordings(monkeypatch, module, text, online, power, other_name, selected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from importlib import import_module
    select_room_action = import_module(module).select_room_action

    snapshot = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": "灯1", "display_name": "阅读灯", "product_type": 3, "online": online, "state": {"power": power}},
        {"label": "灯2", "display_name": other_name, "product_type": 3, "online": True, "state": {"power": False}},
    ]}
    calls = []
    def choose(context, question, options):
        if ("room", "list_devices") in options:
            return None, 0
        calls.append((context, options))
        return (selected if len(calls) == 1 else "clarify"), 2

    assert select_room_action(text, snapshot, choose) == {"target": selected, "action": "clarify", "inference_ms": 4}
    assert len(calls) == 2 and set(calls[0][0]["设备"]) == {"灯1", "灯2"}
    # Target and action both retain the original utterance and registered room.
    assert list(calls[0][0]) == ["网关读取时间", "设备", "各类型能力", "说明", "用户原话"]
    context, options = calls[1]
    assert context["用户原话"] == text and context["选中的设备"] == selected
    assert context["设备"] == calls[0][0]["设备"]
    assert {"turn_on", "turn_off", "keep", "clarify", "brighten", "dim", "warmer", "cooler", "read"} <= set(options)


@pytest.mark.parametrize("name,other,online,power,current,raw,focused", [
    ("阅读灯", "壁灯", True, True, 48, "请把办公室的阅读灯的亮度调到42％", True),
    ("阅读灯", "壁灯", True, True, 4100, "将阅读灯色温设为4100开尔文", True),
    ("阅读灯", "阅读灯", True, True, 48, "把阅读灯亮度调到42%", False),
    ("阅读灯", "壁灯", False, True, 48, "把阅读灯亮度调到42%", False),
    ("阅读灯", "壁灯", True, False, 48, "把阅读灯亮度调到42%", False),
    ("阅读灯", "壁灯", True, True, None, "把阅读灯亮度调到42%", False),
    ("阅读灯", "壁灯", True, True, 48, "明天把阅读灯亮度调到42%", False),
    ("阅读灯", "壁灯", True, True, 48, "把阅读灯亮度调到42K", False),
])
def test_numeric_lamp_decision_keeps_whole_room_and_compares_one_property(
        monkeypatch, name, other, online, power, current, raw, focused):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_room_action

    state = {"power": power, "brightness_percent": 48, "color_temperature_kelvin": 4100}
    state["brightness_percent" if "亮度" in raw else "color_temperature_kelvin"] = current
    room = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": "灯1", "display_name": name, "product_type": 3, "online": online, "state": state},
        {"label": "灯2", "display_name": other, "product_type": 3, "online": True, "state": {}},
    ]}
    calls = []
    def choose(context, question, options):
        if ("room", "list_devices") in options:
            return None, 0
        calls.append((context, set(options)))
        return ("灯1" if len(calls) == 1 else "clarify"), 1

    assert select_room_action(raw, room, choose)["action"] == "clarify"
    assert set(calls[0][0]["设备"]) == {"灯1", "灯2"}
    context, options = calls[1]
    if focused:
        assert calls[0][0]["原话中精确点名的灯"]["设备标签"] == "灯1"
        assert context["当前数值"] == current and context["目标数值"] == (42 if "亮度" in raw else 4100)
        assert {"keep", "clarify"} < options
        assert len(options) == 4
    else:
        assert "当前数值" not in context and context["用户原话"] == raw

@pytest.mark.parametrize("raw", ["打开办公室阅读灯", "麻烦给阅读灯通个电。"])
@pytest.mark.parametrize("vote", ["other", "compound"])
def test_model_can_decline_a_lamp_power_goal_for_either_wording(monkeypatch, raw, vote):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_room_action

    room = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": label, "display_name": name, "product_type": 3, "online": True, "state": {"power": False}}
        for label, name in [("A", "阅读灯"), ("B", "壁灯")]
    ]}
    calls = []

    def choose(state, question, options):
        assert state.get("用户原话", state.get("员工原话")) == raw
        if set(options) == {True, False}:
            stage, answer = "scope", False
        elif "A" in options:
            stage, answer = "target", "A"
        elif "compound" in options:
            assert state["选中的灯"]["名称"] == "阅读灯"
            stage, answer = "goal", vote
        else:
            assert set(state["设备"]) == {"A", "B"} and "brighten" in options
            stage, answer = "device", "clarify"
        calls.append(stage)
        return answer, 1

    def unexpected_group_vote(*args):
        pytest.fail("No shared power goal was selected")

    plan = select_room_action(raw, room, choose, include_inventory=False, include_groups=True,
                              panel_purpose="operate", lamp_members=True,
                              member_batch=unexpected_group_vote, use_member_direction=True)
    assert calls == ["scope", "target", "goal"] + (["device"] if vote == "other" else [])
    assert plan["action"] == "clarify" and plan["inference_ms"] == len(calls)


@pytest.mark.parametrize(("device_vote", "expected"), [("dim", "dim"), ("turn_on", "turn_on"), ("keep", "turn_on")])
def test_satisfied_power_review_preserves_remaining_brightness(monkeypatch, device_vote, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_room_action

    raw = "阅读灯开起来，顺便把亮度设为42%"
    room = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": label, "display_name": name, "product_type": 3, "online": True,
         "state": {"power": True, "brightness_percent": 57}}
        for label, name in (("A", "阅读灯"), ("B", "壁灯"))]}

    def choose(state, question, options):
        assert state.get("用户原话", state.get("员工原话")) == raw
        if set(options) == {True, False}:
            return False, 1
        if "A" in options:
            return "A", 1
        if "compound" in options:
            return "turn_on", 1
        assert "dim" in options and set(state["设备"]) == {"A", "B"}
        return device_vote, 1

    def members(text, names):
        assert text == raw and names == ["阅读灯", "壁灯"]
        return ["turn_on", "preserve"], 1

    plan = select_room_action(raw, room, choose, include_inventory=False, include_groups=True,
                              panel_purpose="operate", lamp_members=True, member_batch=members,
                              use_member_direction=True)
    assert (plan["target"], plan["action"]) == ("A", expected)
    assert plan["inference_ms"] == (3 if device_vote == "dim" else 5)
