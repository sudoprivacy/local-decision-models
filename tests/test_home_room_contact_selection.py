import sys
from pathlib import Path

import pytest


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
    "text,online,power,other_name,selected,focused",
    [
        ("请关闭办公室的阅读灯！", True, True, "壁灯", "灯1", True),
        ("打开阅读灯", True, False, "壁灯", "灯1", True),
        ("明天关闭办公室阅读灯", True, True, "壁灯", "灯1", False),
        ("关闭办公室阅读灯，打开壁灯", True, True, "壁灯", "灯1", False),
        ("关闭办公室阅读灯", True, True, "阅读灯", "灯1", False),
        ("关闭办公室阅读灯", True, True, "壁灯", "灯2", False),
        ("关闭办公室阅读灯", False, True, "壁灯", "灯1", False),
        ("关闭办公室阅读灯", True, None, "壁灯", "灯1", False),
    ],
)
def test_room_power_score_scopes_only_an_exact_online_lamp(monkeypatch, text, online, power, other_name, selected, focused):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_room_action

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
    # The deployed power scorer uses this original prompt, including field order.
    assert list(calls[0][0]) == ["网关读取时间", "设备", "各类型能力", "说明", "用户原话"]
    context, options = calls[1]
    if focused:
        assert context == {"user_request": text, "device": "阅读灯", "current_power": "开" if power else "关"}
        assert set(options) == {"turn_on", "turn_off", "keep", "clarify"}
    else:
        assert context["用户原话"] == text and context["选中的设备"] == selected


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


@pytest.mark.parametrize("paired", [False, True])
def test_mentioned_lamp_does_not_remove_other_targets(monkeypatch, paired):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_room_turn

    text = "阅读灯别动，另一盏现在亮着吗？"
    room = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": label, "display_name": name, "product_type": 3, "online": True, "state": {"power": False}}
        for label, name in [("灯1", "阅读灯"), ("灯2", "壁灯")]
    ]}
    def choose(context, question, options):
        assert context["用户原话"] == text
        if "device" in options:
            return "device", 1
        if "灯1" in options:
            assert set(context["房间设备"]) == {"灯1", "灯2"}
            assert {"灯1", "灯2", "clarify"} <= options.keys()
            return "灯2", 1
        assert "read" in options
        return "read", 1

    def choose_pair(requests):
        choices = [choose(*args)[0] for args in requests]
        return choices, 1

    result = select_room_turn(text, room, choose, choose_pair=choose_pair if paired else None)
    assert (result["target"], result["action"]) == ("灯2", "read")


@pytest.mark.parametrize("names,groups", [
    (["阅读灯", "射灯"], {"全部灯具", "全部阅读灯", "全部射灯"}),
    ([None, None], {"全部灯具"}),
])
def test_model_can_decline_even_the_only_group(monkeypatch, names, groups):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_power_group

    text = "把走廊的那一组关掉"
    room = {"devices": [
        {"label": f"灯{i}", "product_type": 3, **({"display_name": name} if name else {})}
        for i, name in enumerate(names)
    ]}
    def choose(context, question, options):
        assert context["用户原话"] == text
        if 3 in options:
            return 3, 1
        assert set(options) == groups | {"clarify"}
        return "clarify", 1

    assert select_power_group(text, room, choose) == {"target": "clarify", "action": "clarify", "inference_ms": 2}


@pytest.mark.parametrize("text,choices,expected", [
    ("把阅读灯调暖些", [], {"action": "clarify"}),
    ("打开阅读灯并调到9000K", [], {"action": "clarify"}),
    ("阅读灯的4100K只是举例", ["other"], {"action": "clarify"}),
    ("打开阅读灯并调到4100K", [4100, "clarify"], {"action": "clarify"}),
    ("打开阅读灯并调到4100K", [4100, "keep"],
     {"action": "keep", "value": 4100, "open_first": True, "act_now": True}),
    ("打开阅读灯并调到3700K", [3700, "warmer"],
     {"action": "warmer", "value": 3700, "open_first": True, "act_now": True}),
])
def test_compound_open_requires_a_resolved_kelvin_argument(monkeypatch, text, choices, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_selection import select_room_turn

    room = {"observed_at": "2026-01-01T00:00:00Z", "devices": [{
        "label": "灯1", "display_name": "阅读灯", "product_type": 3, "online": True,
        "state": {"power": False, "color_temperature_kelvin": 4100},
    }]}
    answers = iter(["device", "灯1", "open_kelvin", "now", *choices])

    def choose(context, question, options):
        assert context["用户原话"] == text
        answer = next(answers)
        assert answer in options
        return answer, 1

    result = select_room_turn(text, room, choose)
    assert result == {"target": "灯1", "inference_ms": 4 + len(choices), **expected}
