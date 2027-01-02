"""Location review preserves inventory order, repetition and all qualifiers."""

from pathlib import Path

import pytest


@pytest.fixture()
def roster_view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_base_location_slots import roster_view

    return roster_view


def test_slots_are_not_positional_mentions(roster_view):
    names = ("壁灯", "壁灯2", "灯带1", "筒灯")
    roster, material = roster_view("本间", names, "请关掉楼上的筒灯，还有壁灯2，筒灯说的是隔壁的。灯带10呢？")
    assert roster == ("【设备1】", "【设备2】", "【设备3】", "【设备4】")
    assert material == "请关掉楼上的【设备4】，还有【设备2】，【设备4】说的是隔壁的。灯带10呢？"


def test_names_can_include_a_location_but_external_words_survive(roster_view):
    inventory = ("西墙灯", "灯带", "北墙灯", "射灯")
    a, local = roster_view("本间", inventory, "把北墙灯打开")
    b, foreign = roster_view("本间", inventory, "把对面房间的北墙灯打开")
    assert a == b
    assert local == "把【设备3】打开"
    assert foreign == "把对面房间的【设备3】打开"


@pytest.mark.parametrize(
    "room,names,raw",
    [
        ("书房", ["壁灯", "壁灯"], "壁灯"),
        ("厨房", ["灯带1", "灯带１"], "请关灯带1"),
        ("厨房", ["壁灯", "灯带"], "壁灯带"),
        ("厨房", ["【设备1】"], "开灯"),
        ("本间", ["筒灯"], "【设备1】去别处"),
        ("【侧厅】", ["筒灯"], "开筒灯"),
        ("本间", ["甲"], "甲" * 90),
    ],
)
def test_ambiguous_or_excessive_marker_view_rejected(roster_view, room, names, raw):
    with pytest.raises(ValueError):
        roster_view(room, names, raw)
