from collections import Counter

import home_lamp_indicator_pairs as pairs
import pytest


def test_matched_lamps_and_indicators():
    train, held = pairs.split([])
    assert set(pairs.HELD_NAMES).isdisjoint(pairs.NAMES)
    assert set(pairs.HELD_ACCESSORIES).isdisjoint(pairs.ACCESSORIES)
    for rows, total, names, features in ((train, 192, pairs.NAMES, pairs.ACCESSORIES),
                                        (held, 64, pairs.HELD_NAMES, pairs.HELD_ACCESSORIES)):
        assert len(rows) == total
        assert set(n for _, _, n in rows) == set(names)
        assert Counter(y for y, _, _ in rows) == {"power": total // 2, "feature": total // 2}
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a[2] == b[2] and (a[0], b[0]) == ("power", "feature")
            assert not any(word in a[1] for word in features)
            assert any(word in b[1] for word in features)
            assert any(word in a[1] and word in b[1] for word in ("开", "关", "点亮", "熄灭"))


def test_check_prior_data_before_training():
    for partition in pairs.split([]):
        with pytest.raises(ValueError, match="repeated"):
            pairs.split([partition[-1][1]])
