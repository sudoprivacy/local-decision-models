from collections import Counter

import pytest
from home_lamp_order_pairs import HELD as ORDER_HELD
from home_lamp_order_pairs import TRAIN as ORDER_TRAIN
from home_lamp_suffix_pairs import _FEATURE, _POWER, _UNSEEN, HELD, TRAIN, split


def test_only_the_object_changes_in_each_pair():
    assert set(_FEATURE).isdisjoint(_UNSEEN)
    fit, held = split([], ORDER_TRAIN + ORDER_HELD)
    for rows, names, parts in ((fit, TRAIN, _FEATURE), (held, HELD, _UNSEEN)):
        assert len(rows) == len(names) * 24
        assert Counter(v[2] for v in rows) == {n: 24 for n in names}
        for i in range(0, len(rows), 2):
            (a, left, lamp), (b, right, other) = rows[i:i+2]
            assert (a, b, lamp) == ("power", "feature", other)
            label = max((n for n in _POWER if n in left), key=len)
            feature, = (n for n in parts if n in right)
            assert left.replace(label, "_") == right.replace(feature, "_")
            assert left.index(label) < left.index(lamp)
            assert right.index(feature) < right.index(lamp)
            assert ("关" if i % 4 else "开") in left.replace(label, "")


def test_late_device_split_rejects_normalized_repeats():
    for group in split([], []):
        for _, raw, name in (group[0], group[-1]):
            with pytest.raises(ValueError, match="Fixture"):
                split([], [" " + name])
            with pytest.raises(ValueError, match="Duplicate"):
                split([raw + "！"], [])
