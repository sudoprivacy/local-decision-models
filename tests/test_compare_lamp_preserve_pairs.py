from collections import Counter

import pytest
from compare_lamp_preserve_pairs import check, trials

LAMPS = [dict(label=f"L{i}", display_name=f"灯{i}") for i in range(4)]


def test_frozen_members():
    rows = list(trials(LAMPS))
    assert len(rows) == 64 and len({row["text"] for row in rows}) == 64
    assert Counter(len(row["members"]) for row in rows) == {0: 20, 1: 36, 2: 8}
    assert rows[0]["text"] == "开灯0就好，灯1保持" and rows[0]["members"] == ["L0"]
    assert rows[8]["text"] == "灯0保持，打开灯1" and rows[8]["members"] == ["L1"]
    assert rows[15]["initially_on"] and rows[15]["members"] == ["L3"]
    assert rows[39]["members"] == ["L3", "L0"]
    with pytest.raises(ValueError):
        list(trials(LAMPS[:3] + LAMPS[:1]))


def test_unseen_phrasing_and_reversed_roles():
    rows = list(trials(LAMPS, rephrased=True))
    assert len(rows) == 80 and len({row["text"] for row in rows}) == 80
    assert Counter(len(row["members"]) for row in rows) == {0: 32, 1: 32, 2: 16}
    assert {row["text"] for row in trials(LAMPS)}.isdisjoint(row["text"] for row in rows)
    assert rows[11]["members"] == ["L0"] and rows[11]["text"] == "灯3按现在的来，灯0点亮吧"
    assert rows[32]["members"] == ["L0", "L1"]
    assert rows[48]["action"] is None


def test_do_not_confuse_mention_with_execution():
    rows = list(trials(LAMPS))
    plan = dict(action="turn_on", target="L0", executed=False)
    assert check(rows[0], plan)
    assert not check(rows[0], plan | {"members": ["L0", "L1"]})
    assert not check(rows[0], plan | {"members": ["L0", "L0"]})
    assert not check(rows[0], plan | {"action": "turn_off"})
    assert not check(rows[8], plan)
    assert check(rows[36], plan | {"members": ["L1", "L0"]})
    assert not check(rows[44], plan)
    assert check(rows[44], dict(action="hold", executed=False))
    for action in ("keep", "clarify", "help_request", "future_rule", "text_request", "unsupported"):
        assert check(rows[44], dict(action=action, executed=False))
        assert not check(rows[44], dict(action=action, members=["L0"], executed=False))
    assert not check(rows[44], dict(action="unexpected", executed=False))
    with pytest.raises(ValueError):
        check(rows[0], dict(action="turn_on", target="L0"))
