"""Scope evidence may veto a proposal. It must never manufacture another action."""

from itertools import product

import pytest

from ldm import home_base as h
from ldm.home_base_scope import _channels, _norm, _paired_channels, target_conflict
from ldm.home_base_yeelight import advise, advise_profile
from ldm.home_profile import build_home_profile

ROOM = h.Room("示例间", (h.Device("面板2", "panel", (1, 2)), h.Device("长灯", "lamp")))
CH2 = h.Decision("write", (("面板2", "close:2"),))


@pytest.mark.parametrize(
    "selector", ["第二路", "通道2", "二号触点", "第２路", "触点 2", "第2个接点", "2号通道"]
)
def test_explicit_target(selector):
    assert target_conflict(ROOM, "面板2的" + selector + "接通", CH2, ()) is None


@pytest.mark.parametrize(
    "count", ["一个触点", "一 个 接点", "两个触点", "２ 个通道", "2个回路", "几个触点", "触点2个", "两路"]
)
def test_quantity_is_neither_an_address_nor_permission_for_the_other_action(count):
    text = f"合上面板2的{count}，也开长灯"
    assert _channels(_norm(text), ROOM) == []
    for op in ("close:1", "close:2", "backlight_on"):
        plan = h.Decision("write", (("面板2", op), ("长灯", "on")))
        assert target_conflict(ROOM, text, plan, ()) == "channel_conflict"
    for keep in ((), ("面板2",)):
        plan = h.Decision("write", (("长灯", "on"),), keep)
        assert target_conflict(ROOM, text, plan, ()) == "channel_conflict"
    assert target_conflict(ROOM, text, h.Decision("read"), ()) is None


@pytest.mark.parametrize("selector", ["第一个触点", "第 １ 个 接点", "第一路", "触点1", "１号通道"])
def test_ordinal_and_explicit_address_still_identify_one_channel(selector):
    text = f"合上面板2的{selector}，也开长灯"
    plan = h.Decision("write", (("面板2", "close:1"), ("长灯", "on")))
    assert _channels(_norm(text), ROOM) == ["1"]
    assert target_conflict(ROOM, text, plan, ()) is None
    assert target_conflict(ROOM, text, CH2, ()) == "channel_conflict"


def test_count_cannot_be_rescued_by_a_selector_elsewhere_or_another_device():
    room = h.Room("测试", (*ROOM.devices, h.Device("继电器", "relay", (1, 2))))
    plan = h.Decision("write", (("面板2", "close:2"), ("继电器", "open:1")))
    text = "面板2的两个触点闭合，继电器第一路断开"
    assert _channels(_norm(text), room) == ["1"]
    assert not _paired_channels(room, text, plan)
    assert target_conflict(room, text, plan, (), paired_channels=True) == "channel_conflict"
    assert target_conflict(ROOM, "接通面板2第二路，另外闭合一个触点", CH2, ()) == "channel_conflict"


def test_registered_device_label_is_not_a_count():
    room = h.Room("测试", (h.Device("两路开关", "panel", (1, 2)),))
    plan = h.Decision("write", (("两路开关", "close:2"),))
    assert target_conflict(room, "两路开关第 ２ 个触点闭合", plan, ()) is None


@pytest.mark.parametrize("kind,name,limit", [("panel", "按键2", 6), ("relay", "两路盒3", 2)])
def test_quantity_and_ordinal_across_supported_catalogs(kind, name, limit):
    for count in range(1, limit + 1):
        device = h.Device(name, kind, tuple(range(1, count + 1)))
        room = h.Room("体验间", (device, h.Device("阅读灯", "lamp")))
        for ch, term, (verb, op), first in product(
            device.channels,
            ("触点", "接点", "回路", "通道"),
            (("闭合", "close"), ("断开", "open")),
            (True, False),
        ):
            prefix = ("" if first else "打开阅读灯，") + verb + name + "的"
            suffix = "，打开阅读灯" if first else ""
            for word in (str(ch), "一二三四五六"[ch - 1], "１２３４５６"[ch - 1]):
                quantity = prefix + word + "个" + term + suffix
                assert not _channels(_norm(quantity), room)
                for number in device.channels:
                    plan = h.Decision("write", ((name, f"{op}:{number}"), ("阅读灯", "on")))
                    assert target_conflict(room, quantity, plan, ()) == "channel_conflict"
                    for address in (f"第{word}个{term}", f"{word}号{term}", term + word):
                        text = prefix + address + suffix
                        assert (target_conflict(room, text, plan, ()) is None) == (number == ch)


@pytest.mark.parametrize(
    "selector",
    [
        "",
        "第四路",
        "四号触点",
        "第12路",
        "1号通道",
        "第十二路",
        "触点 1",
        "第二路和第一路",
        "第-2路",
        "第1.2路",
        "第二十路",
    ],
)
def test_no_substitute(selector):
    assert target_conflict(ROOM, "面板2的" + selector + "接通", CH2, ()) == "channel_conflict"


def test_whole_plan_abstains_when_one_contact_conflicts():
    text = "打开长灯，面板2的第4路接通"

    def scorer(rows):
        assert len(rows) == 3 and all(s["用户原话"] == text for s, _ in rows)
        return [
            [float(k == vote) for k in q["codes"]]
            for q, vote in zip(h.questions(ROOM, text), ["pair", "on", "close:2"], strict=True)
        ], 5

    result = advise(ROOM, text, scorer)
    assert result["route"] == "stop" and result["steps"] == [] and result["abstained"] == "channel_conflict"
    assert not result["executed"]


def test_channel_from_another_panel_is_not_evidence():
    room = h.Room("测试", (*ROOM.devices, h.Device("面板3", "panel", (1, 2))))
    assert target_conflict(room, "面板3第2路闭合", CH2, ()) == "channel_conflict"
    assert target_conflict(room, "面板3第2路不动，闭合面板2", CH2, ()) == "channel_conflict"
    assert target_conflict(room, "面板2第2路闭合", CH2, ()) is None


def test_numbered_endpoint_prefix_is_not_a_second_mention():
    room = h.Room("样板间", (h.Device("按钮1", "panel", (1,)), h.Device("按钮10", "panel", (1,))))
    plan = h.Decision("write", (("按钮10", "open:1"),))
    assert target_conflict(room, "按钮10的第1路请断开", plan, ()) is None


def test_room_guard_can_only_use_room_names_that_were_supplied():
    plan = h.Decision("write", (("长灯", "on"),))
    text = "把另一间的长灯打开"
    assert target_conflict(ROOM, text, plan, ()) is None
    assert target_conflict(ROOM, text, plan, ("另一间", "示例间")) == "room_conflict"


@pytest.mark.parametrize(
    "names", [("别处",), ("示例间", "示例间"), ("示例间", ""), ("示例间", "A", "Ａ"), "示例间"]
)
def test_ambiguous_site(names):
    with pytest.raises(ValueError):
        target_conflict(ROOM, "面板2第2路闭合", CH2, names)


def test_site_reads_full_registry_locally():
    source = {
        "rooms": [{"id": 1, "n": "厅甲"}, {"id": 2, "n": "厅乙"}, {"id": 3, "n": "不进模型的名字"}],
        "nodes": [{"id": 2, "pt": 3, "n": "长灯", "params": {"p": False}}],
    }
    topology = [dict(id=2, roomid=1, nt=2)]
    profile = build_home_profile(source, "b" * 32, "2026-12-02T10:00:00+08:00")
    calls = []

    def scorer(rows):
        calls.append(rows)
        assert "不进模型的名字" not in str(rows)
        return [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], 7

    for target, expected in [("厅甲", "write"), ("厅乙", "stop")]:
        proposal = advise_profile(profile, topology, 1, f"请开{target}的长灯", scorer)
        assert proposal["route"] == expected
        assert proposal["executed"] is False
        if expected == "stop":
            assert proposal["abstained"] == "room_conflict" and proposal["steps"] == []
    assert len(calls) == 2
