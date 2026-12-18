from collections import Counter

import home_lamp_object_order as order
import pytest


def test_direction_and_object_order_are_crossed_for_every_name():
    fit, check = order.split([])
    assert set(order.TRAIN_NAMES).isdisjoint(order.HELD_NAMES)
    assert set(order.TRAIN_FEATURES).isdisjoint(order.HELD_FEATURES)
    for rows, names, features, count in ((fit, order.TRAIN_NAMES, order.TRAIN_FEATURES, 256),
                                          (check, order.HELD_NAMES, order.HELD_FEATURES, 96)):
        assert len(rows) == count
        assert set(name for _, _, name in rows) == set(names)
        assert Counter(tag for tag, *_ in rows) == {"power": count // 2, "feature": count // 2}
        for i in range(0, count, 4):
            group = rows[i:i + 4]
            assert len({row[2] for row in group}) == 1
            assert [row[0] for row in group] == ["power", "feature"] * 2
            for k in (0, 2):
                a, b, name = group[k][1], group[k + 1][1], group[k][2]
                feature, = [term for term in features for word in ("电源", "开关", "电源开关")
                            if b.count(term) == 1 and b.replace(term, word) == a]
                assert (b.index(feature) < b.index(name)) == (k == 0)


def test_disjoint_from_existing_turns_and_examples():
    for part in order.split([]):
        with pytest.raises(ValueError, match="repeated"):
            order.split([part[0][1]])
