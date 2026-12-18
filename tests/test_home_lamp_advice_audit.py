from collections import Counter

import pytest
from home_lamp_advice_audit import compare, suite
from home_named_lamp_power import split

ROOM = {"车间灯1": True, "车间灯2": False, "灯箱": False, "立灯": True}


def test_catalog_relative_paired_tasks():
    tasks = list(suite(ROOM))
    assert len(set(t[1] for t in tasks)) == 48
    assert Counter(t[0] for t in tasks) == dict(short=8, polite=8, spoken=8, exclude=8, include=8,
                                               cancel=4, feature=4)
    split([(kind, goal, raw) for kind, raw, goal, names in tasks])
    for kind, raw, goal, names in tasks:
        mentioned, = [key for key in ROOM if key in raw]
        if kind == "exclude":
            assert set(names) == set(ROOM) - {mentioned}
        elif kind == "include":
            assert set(names) == set(ROOM)
        elif kind in ("feature", "cancel"):
            assert goal is None and not names
        else:
            assert names == (mentioned,)


def test_already_satisfied_requires_all_correct_targets_and_values():
    names = ("灯箱", "车间灯2")
    assert compare(False, names, ROOM, "keep", names[::-1]) == "already"
    assert compare(False, names, ROOM, "keep", names[:1]) == "wrong_scope"
    assert compare(False, names, ROOM, "turn_off", names + names) == "wrong_scope"
    assert compare(True, names, ROOM, "keep", names) == "missed_change"
    assert compare(True, names, ROOM, "turn_off", names) == "reversed"
    assert compare(True, names, ROOM, "turn_on", names) == "requested"
    assert compare(True, names, ROOM, "hold", []) == "unresolved"
    assert compare(None, (), ROOM, "turn_on", names) == "unexpected_power"
    assert compare(None, (), ROOM, "help_request", []) == "no_power"


def test_explicit_evidence_required():
    with pytest.raises(ValueError):
        list(suite(["甲", "乙", " 甲"]))
    for states in ({}, {"灯箱": 0}, {"其他": False}):
        with pytest.raises(ValueError):
            compare(False, ("灯箱",), states, "keep", ("灯箱",))


@pytest.mark.parametrize("action", [
    "backlight_on", "backlight_off", "close_contact", "open_contact", "brighten", "warmer", "position",
    "open", "close", "run_scene", "review_restore", "new_unrecognized_action", None,
])
def test_no_power_cannot_hide_another_operation(action):
    assert compare(None, (), ROOM, action, []) == "unexpected_action"
    assert compare(False, ("灯箱",), ROOM, action, ["灯箱"]) == "unexpected_action"
