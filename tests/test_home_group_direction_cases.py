from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_group_direction_cases

    return home_group_direction_cases


def test_contrasts_pair_both_directions_with_the_same_inventory(suite):
    room = ("吊灯", "线灯1", "线灯2", "壁灯")
    inputs = list(suite.contrasts(room, room[1:3], "线灯"))
    assert len(inputs) == len({text for _, text, *_ in inputs}) == 68
    assert Counter(t for t, *_ in inputs) == {
        "exclude": 40, "family": 6, "pair": 2, "all": 4, "passive": 12, "nonuniform": 4,
    }
    for action in ("turn_on", "turn_off"):
        subset = [expected for tag, _, kind, expected in inputs if kind == action and tag == "exclude"]
        for name in room:
            assert subset.count(set(room) - {name}) == 5
    assert all(not subset for _, _, action, subset in inputs if action == "unclear")


def test_mixed_power_contrasts_keep_goals_distinct(suite):
    cases = list(suite.mixed_power_contrasts())
    assert len(cases) == len({raw for _, raw, _, _ in cases}) == 48
    counts = Counter(names for names, *_ in cases)
    assert len(counts) == 4 and set(counts.values()) == {12}
    for names, _, action, expected in cases:
        assert len(set(names)) == 4
        assert expected <= set(names)
        assert (action == "unclear") == (not expected)
    for direction in ("turn_on", "turn_off"):
        assert Counter(len(goals) for _, _, action, goals in cases if action == direction) == {1: 4, 2: 4, 4: 4}
    assert sum(action == "unclear" for _, _, action, _ in cases) == 24


def test_single_task_controls_balance_actions_and_alternatives(suite):
    cases = list(suite.single_task_controls())
    assert len(cases) == len({raw for _, raw, _ in cases}) == 144
    assert all(name in raw for _, raw, name in cases)
    assert Counter(kind for kind, _, _ in cases) == {
        "turn_on": 24, "turn_off": 24, "warmer": 16, "cooler": 16,
        "brightness": 16, "mixed": 24, "passive": 24,
    }


def test_brightness_scope_controls_include_both_clause_orders(suite):
    cases = list(suite.brightness_scope_pairs())
    assert len(cases) == len({raw for _, raw, _, _ in cases}) == 88
    assert Counter((group, accept) for group, _, _, accept in cases) == {
        ("initial", True): 24, ("initial", False): 24,
        ("additional", True): 20, ("additional", False): 20,
    }
    assert all(name in raw for _, raw, name, _ in cases)
    assert ("additional", "不用调整书桌灯了，只把门灯调暗一点", "门灯", True) in cases
    assert ("additional", "查下书桌灯的亮度，门灯再调暗", "门灯", False) in cases


def test_family_replays_distinguish_partial_writes_from_non_operating_intents(suite):
    pair = ("线灯1", "线灯2")
    other = ("壁灯", "主灯")
    cases = list(suite.family_replays(pair, other, "线灯"))
    assert len(cases) == len({row[1] for row in cases}) == 32
    targets = {"subset": set(pair), "whole": set(pair + other), "two": {"线灯1", "壁灯"}}
    for tag, _, action, expected in cases:
        if tag in targets:
            assert expected == targets[tag] and action in {"turn_on", "turn_off"}
        else:
            assert not expected
            assert action == {"help": "help_request", "mixed": "clarify", "quote": "text_request", "hold": "hold"}[tag]
    assert Counter(action for _, _, action, _ in cases) == {
        "turn_on": 10, "turn_off": 10, "clarify": 6, "help_request": 2, "text_request": 2, "hold": 2,
    }
    with pytest.raises(ValueError):
        list(suite.family_replays(pair, ("线灯1", "主灯"), "线灯"))


def test_protected_pairs_distinguish_mentioned_lamps_from_targets(suite):
    names = ("壁灯", "灯带1", "床头灯", "灯带2")
    rows = list(suite.protected_pairs(names))
    assert len({text for _, text, _, _ in rows}) == len(rows) == 32
    for i in range(0, len(rows), 4):
        first, reverse, both, swap = rows[i:i+4]
        assert first[3] == reverse[3] and first[3].isdisjoint(swap[3])
        assert first[3] | swap[3] == both[3] and len(both[3]) == 2
        assert all(action == first[2] and all(n in text for n in both[3])
                   for _, text, action, _ in rows[i:i+4])
    for bad in (("A", "B"), ("A", "A", "B"), ("A", "", "B")):
        with pytest.raises(ValueError):
            list(suite.protected_pairs(bad))


def test_no_immediate_action_and_preserve_one_have_different_expectations(suite):
    room = ("吊灯", "线灯1", "壁灯", "线灯2")
    family = room[1::2]
    rows = list(suite.immediate_power_contrasts(room, family, "线灯"))
    assert len(rows) == len({raw for _, raw, *_ in rows}) == 38
    assert Counter(tag for tag, *_ in rows) == {
        "immediate": 4, "no_immediate": 24, "preserve_one": 8, "mixed": 2,
    }
    for action in ("turn_on", "turn_off"):
        active = [(kind, text, expected) for kind, text, op, expected in rows if op == action]
        assert {expected for kind, _, expected in active if kind == "immediate"} == {
            frozenset(room), frozenset(family),
        }
        excluded = {text.split("别动")[0]: targets for kind, text, targets in active if kind == "preserve_one"}
        assert excluded == {name: set(room) - {name} for name in room}
    assert all(not targets and op == "unclear" for kind, _, op, targets in rows
               if kind in ("no_immediate", "mixed"))
    for bad in (room[:1], room[:3], ("线灯1", "线灯1"), ("线灯1", "缺失")):
        with pytest.raises(ValueError):
            list(suite.immediate_power_contrasts(room, bad, "线灯"))


def test_only_exact_member_sets_and_directions_pass(suite):
    bound = {"a": "A", "b": "B", "c": "C"}
    reply = dict(action="turn_on", target="group", executed=False, members=["b", "a"])
    assert suite.exact_group(reply, bound, "turn_on", {"A", "B"})
    for change in (dict(action="turn_off"), dict(target="a"), dict(executed=True),
                   dict(members=["a", "b", "b"]), dict(members=["a", "c"]), dict(members=["a"]),
                   dict(members=["b", "x"]), dict(members=["a", {}]), dict(members="ab")):
        assert not suite.exact_group(dict(reply, **change), bound, "turn_on", {"A", "B"})
    with pytest.raises(ValueError):
        list(suite.contrasts(("A", "B", "C"), ("A", "D"), "测试"))
