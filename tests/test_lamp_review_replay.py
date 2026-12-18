from collections import Counter

import pytest
from home_lamp_review_replay import matches, probes
from home_power_pause_pairs import splits


def test_frozen_pairs_holdout_and_replay_positions():
    names = ["示例灯甲", "示例灯乙", "示例灯丙", "示例灯丁"]
    rows = list(probes(names))
    assert len(rows) == 228
    assert Counter(row[0] for row in rows) == {"power": 120, "pause": 60, "guide": 16, "quote": 16, "later": 16}
    assert len({(r[3], r[4]) for r in rows}) == len(rows)
    for index, (group, k, j, raw, before, expected) in enumerate(rows):
        assert names[j] in raw
        if group == "power":
            assert index == k*8+j*2+int(before)
            assert expected in {"turn_on", "turn_off", "keep"}
        else:
            assert expected is None
    assert [len(x) for x in splits([r[3] for r in rows])] == [192, 128, 192]
    with pytest.raises(ValueError):
        list(probes(names[:2]*2))


def test_pause_must_not_create_an_action():
    yes = {"mode": "advice", "executed": False, "target": "a", "action": "turn_on"}
    assert matches(yes, "a", "turn_on")
    assert not matches(yes, "b", "turn_on")
    assert not matches(yes, "a", None)
    assert not matches(dict(yes, action="unrecognized"), "a", None)
    assert not matches(dict(yes, action="hold", members=["a"]), "a", None)
    assert matches(dict(yes, action="hold"), "a", None)
    with pytest.raises(ValueError):
        matches(dict(yes, executed=True), "a", "turn_on")


def test_withdrawals_have_no_training_and_holdout_collisions():
    train, held, original = splits([])
    for rows in train, held, original:
        assert all(x[0] == "operate" and y[0] == "pause" for x, y in zip(rows[::2], rows[1::2], strict=True))
    with pytest.raises(ValueError):
        splits([train[0][1]])
