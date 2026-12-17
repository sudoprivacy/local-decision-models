from collections import Counter

import pytest
from home_lamp_feature_probe import fixtures, transfer
from home_lamp_function_pairs import supplement


def test_lamp_power_and_function_splits():
    transfer_set = [q for _, q in transfer()]
    train, evaluation = fixtures(transfer_set, include_named_features=True)
    extra, held = supplement(transfer_set + [q for _, q in train + evaluation])
    assert len(train + extra) == 1232
    assert {row[2] for row in extra}.isdisjoint(row[2] for row in held)
    for rows, count in ((extra, 200), (held, 48)):
        assert Counter(row[0] for row in rows) == {"power": count, "feature": count}
        for positive, negative in zip(rows[::2], rows[1::2], strict=True):
            assert positive[2] == negative[2]
            assert (positive[0], negative[0]) == ("power", "feature")
            assert positive[1].count(positive[2]) == negative[1].count(negative[2]) == 1
    for colliding in (extra[0][1], held[-1][1]):
        with pytest.raises(ValueError):
            supplement([colliding])
