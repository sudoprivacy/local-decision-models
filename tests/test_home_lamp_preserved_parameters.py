from collections import Counter

import home_lamp_preserved_parameters as xp
import pytest


def test_preservation_corpus_has_complete_pairs_and_separate_vocabulary():
    train, held = xp.split([])
    for left, right in ((xp.TRAIN_NAMES, xp.TEST_NAMES), (xp.TRAIN_KEEP, xp.TEST_KEEP),
                        (xp.TRAIN_FEATURES, xp.TEST_FEATURES)):
        assert set(left).isdisjoint(right)
    for rows, count, features in ((train, 96, xp.TRAIN_FEATURES), (held, 32, xp.TEST_FEATURES)):
        assert Counter(k for k, *_ in rows) == {"power": count, "feature": count}
        for (a, x, name), (b, y, name2) in zip(rows[::2], rows[1::2], strict=True):
            assert a == "power" and b == "feature" and name == name2
            assert sum(y == x.replace(name, name + "的" + word) for word in features) == 1


def test_no_reuse_of_older_inputs():
    train, held = xp.split([])
    for text in (train[-1][1], held[0][1]):
        with pytest.raises(ValueError, match="overlapping"):
            xp.split([text])


def test_synonym_pairs_and_independent_holdout():
    first, second = xp.split([])
    train, held = xp.light_split([text for _, text, _ in first + second])
    assert set(xp.TEST_INDICATORS).isdisjoint(xp.TRAIN_INDICATORS)
    for rows, count, features in ((train, 64, xp.TRAIN_INDICATORS), (held, 24, xp.TEST_INDICATORS)):
        assert Counter(k for k, *_ in rows) == {"power": count, "feature": count}
        for (a, x, name), (b, y, name2) in zip(rows[::2], rows[1::2], strict=True):
            assert a == "power" and b == "feature" and name == name2
            assert sum(y == x.replace(name, name + "的" + word) for word in features) == 1
    with pytest.raises(ValueError, match="Invalid light pair"):
        xp.light_split([held[0][1]])
