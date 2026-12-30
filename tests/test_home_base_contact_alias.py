"""The extra contact-role view is a bound experiment, never an actuation request."""

from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_base import Device, Room

ROOM = Room(
    "样板间", (Device("门边继电器2", "relay", (1, 2)), Device("墙键", "panel", (1,)), Device("壁灯", "lamp"))
)
TEXT = "闭合门边继电器2第1路"


@pytest.fixture
def alias(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_alias

    return home_base_contact_alias


def trace(alias, batch, choices):
    scores = [[float(c == answer) for c in q["codes"]] for q, answer in zip(batch, choices, strict=True)]
    return alias.score_batch(batch, lambda _: (scores, 9), turn_review=True)


@pytest.mark.parametrize("text,word", [(TEXT, "继电器甲"), ("断开墙键第1路", "开关面板甲")])
def test_alias_role_only_and_no_changed_channels(alias, text, word):
    batch = alias.questions(ROOM, text)
    initial = alias.turn.questions(ROOM, text)
    assert batch[:2] + batch[-1:] == initial
    q, test = batch[1:3]
    assert q["question"] == test["question"] and q["codes"] == test["codes"]
    assert q["state"]["用户原话"] == text and test["state"]["指定对象"] == word
    assert test["state"]["用户原话"] == text.replace(q["state"]["指定对象"], word)
    assert list(test["state"]["点名对象"]) == [word]
    test["question"]["options"].reverse()
    assert batch[:2] + batch[-1:] == initial


@pytest.mark.parametrize(
    "text",
    [
        "壁灯打开",
        "房间里的设备",
        "墙键闭合，墙键断开",
        "墙键和门边继电器2",
        "闭合门边继电器20",
        "墙键与开关面板甲",
    ],
)
def test_unsupported_or_ambiguous_scope(alias, text):
    with pytest.raises(ValueError):
        alias.questions(ROOM, text)


def test_alias_collision_with_unmentioned_name(alias):
    room = Room(ROOM.name, ROOM.devices + (Device("继电器甲", "lamp"),))
    with pytest.raises(ValueError, match="ambiguous"):
        alias.questions(room, TEXT)


def test_separate_counterfactuals_and_no_renamed_address(alias):
    q = alias.questions(ROOM, TEXT)
    receipt = trace(alias, q, ["one", "open:1", "close:1", "named_now"])
    before = deepcopy(receipt)
    original, other = alias.compare(ROOM, TEXT, receipt)
    assert original.steps == (("门边继电器2", "open:1"),)
    assert other.steps == (("门边继电器2", "close:1"),)
    assert receipt == before
    receipt["votes"][2][0] = "open:1"
    with pytest.raises(ValueError, match="unbound"):
        alias.compare(ROOM, TEXT, receipt)
    with pytest.raises(ValueError, match="unbound"):
        alias.compare(ROOM, TEXT + "。", before)
    before["votes"].pop(1)
    with pytest.raises(ValueError, match="scores"):
        alias.compare(ROOM, TEXT, before)


@pytest.mark.parametrize(
    "route,review", [("stop", "hold"), ("one", "hold"), ("read", "observe"), ("one", "observe")]
)
def test_extra_view_cannot_change_route_or_review(alias, route, review):
    q = alias.questions(ROOM, TEXT)
    receipt = trace(alias, q, [route, "open:1", "close:1", review])
    a, b = alias.compare(ROOM, TEXT, receipt)
    assert a.route == b.route == "stop"
    assert not a.steps and not b.steps
