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
