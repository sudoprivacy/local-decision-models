from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from home_room_selection import select_room_action

RAW = "  麻烦开下演示灯  "
ROOM = {"observed_at": "2026-12-14T01:00:00Z", "devices": [
    dict(product_type=3, display_name="筒灯", label="灯甲", online=True, state={"power": False}, demo_lamp=True),
    dict(product_type=3, display_name="射灯", label="灯乙", online=True, state={"power": False}),
]}


def test_pair_ends_before_membership_check():
    events = []

    @contextmanager
    def pair():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def members(raw, names):
        assert raw == RAW and names == ["筒灯", "射灯"]
        events.append("members")
        return ["turn_on", "preserve"], 5

    def choose(state, question, options):
        assert state["用户原话"] == RAW
        choice = "turn_on" if "选中的设备" in state else "灯甲"
        assert choice in options
        events.append(choice)
        return choice, 3

    reply = select_room_action(RAW, ROOM, choose, include_inventory=False, include_groups=True,
                               room_pair=pair, panel_purpose="operate", use_member_direction=True,
                               group_pair=lambda *_: ((False, "lamp"), 4), member_batch=members)
    assert events == ["enter", "灯甲", "turn_on", "exit", "members"]
    assert reply == {"target": "灯甲", "action": "turn_on", "inference_ms": 15}


def test_exception_releases_pair_and_read_never_enters():
    events = []

    @contextmanager
    def pair():
        try:
            yield
        finally:
            events.append("exit")

    with pytest.raises(RuntimeError):
        select_room_action(RAW, ROOM, Mock(side_effect=RuntimeError), include_inventory=False,
                           panel_purpose="operate", room_pair=pair)
    answer = select_room_action("哪盏灯开着", ROOM, Mock(return_value=("clarify", 1)),
                                include_inventory=False, panel_purpose="read", room_pair=pair)
    assert answer["action"] == "clarify" and events == ["exit"]
