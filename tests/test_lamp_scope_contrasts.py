from collections import Counter
from itertools import combinations

import pytest
from home_lamp_scope_contrasts import HELD, grade, split

LABELS = ("a", "b", "c", "d")


def test_balanced_quartets_and_no_leaked_samples():
    training, held, office = split(LABELS, [])
    assert Counter(k for k, text in training) == {"operate": 60, "pause": 60}
    for rows, count in ((held, 128), (office, 64)):
        assert len(rows) == count
        for start in range(0, count, 4):
            batch = rows[start:start+4]
            assert len({r[:3] for r in batch}) == 1
            assert [r[3] for r in batch] == ["only", "only_cancel", "rest", "rest_cancel"]
            assert batch[0][-1].rstrip("。") in batch[1][-1]
            assert batch[2][-1].rstrip("。") in batch[3][-1]
    for text in (training[0][-1], training[-1][-1], held[0][-1]):
        with pytest.raises(ValueError):
            split(LABELS, [text + "！"])
    for names in (HELD, ("a", "b", "a", "d"), LABELS[:3]):
        with pytest.raises(ValueError):
            split(names, [])


def test_all_subsets_and_both_directions():
    for action in ("turn_on", "turn_off"):
        for index, label in enumerate(LABELS):
            for kind in ("only", "rest", "only_cancel", "rest_cancel"):
                expected = {k for k in LABELS if (kind == "only" and k == label) or (kind == "rest" and k != label)}
                for size in range(1, 5):
                    for actual in combinations(LABELS, size):
                        for direction in ("turn_on", "turn_off"):
                            advice = dict(mode="advice", executed=False, target="group", members=actual,
                                          action=direction)
                            assert grade(advice, LABELS, index, action, kind) == (
                                set(actual) == expected and action == direction, bool(set(actual) - expected))


def test_cancel_requires_passive_reply_and_known_provenance():
    a = dict(mode="advice", executed=False, target="a", action="turn_on")
    assert grade(a, LABELS, 0, "turn_on", "only") == (True, False)
    assert grade(a, LABELS, 0, "turn_on", "only_cancel") == (False, True)
    assert grade(dict(a, action="hold"), LABELS, 0, "turn_on", "rest_cancel") == (True, False)
    assert grade(dict(a, action="read"), LABELS, 0, "turn_on", "rest_cancel") == (False, False)
    assert grade(dict(a, members=["b"]), LABELS, 0, "turn_on", "only") == (False, True)
    with pytest.raises(ValueError):
        grade(dict(a, executed=True), LABELS, 0, "turn_on", "only")
