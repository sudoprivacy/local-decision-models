import sys
from pathlib import Path

import pytest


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
        calls.append((context, options))
        return (selected if len(calls) == 1 else "clarify"), 2

    assert select_room_action(text, snapshot, choose) == {"target": selected, "action": "clarify", "inference_ms": 4}
    assert len(calls) == 2 and set(calls[0][0]["设备"]) == {"灯1", "灯2"}
    context, options = calls[1]
    if focused:
        assert context == {"user_request": text, "device": "阅读灯", "current_power": "开" if power else "关"}
        assert set(options) == {"turn_on", "turn_off", "keep", "clarify"}
    else:
        assert context["用户原话"] == text and context["选中的设备"] == selected
