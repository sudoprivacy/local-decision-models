from collections import Counter

import pytest
from home_lamp_short_pairs import HELD, TRAIN, split


def test_matched_pairs_change_only_the_object():
    train, held = split([], [])
    for rows, names, count in ((train, TRAIN, 256), (held, HELD, 96)):
        assert len(rows) == count
        assert set(n for _, _, n in rows) == set(names)
        for (a, power, lamp), (b, feature, other) in zip(rows[::2], rows[1::2], strict=True):
            assert (a, b, lamp) == ("power", "feature", other)
            assert power.endswith(("点亮", "熄灭", "打开", "关闭", "吧"))
            before, after = power.split(lamp)
            assert feature.startswith(before + lamp) and feature.endswith(after)
            assert len(feature) > len(power)
        assert Counter(kind for kind, _, _ in rows) == {"power": count // 2, "feature": count // 2}
    assert set(TRAIN).isdisjoint(HELD)


def test_reserve_both_sides_and_normalize_spelling():
    train, held = split([], [])
    for rows in (train, held):
        for _, raw, name in (rows[0], rows[-1]):
            with pytest.raises(ValueError, match="request"):
                split([" ".join(raw) + "！"], [])
            with pytest.raises(ValueError, match="fixture"):
                split([], [name.replace("5", "５") + " "])
