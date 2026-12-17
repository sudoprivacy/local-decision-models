from collections import Counter

import pytest
from home_spoken_pause_probe import dataset, pairs


def test_pause_holdout_excludes_room_names_and_whole_contrast_pairs():
    train, test = dataset([])
    assert Counter(k for k, _ in train) == {"operate": 384, "pause": 384}
    assert Counter(k for k, _ in test) == {"operate": 96, "pause": 96}
    assert set(t for k, t in train).isdisjoint(t for k, t in test)
    direct, pause = next(pairs())
    held, same_test = dataset([" " + direct + "！"])
    assert len(held) == len(train) - 2
    assert {direct, pause}.isdisjoint(t for k, t in held)
    assert same_test == test


def test_empty_training_split_is_not_evidence():
    with pytest.raises(ValueError, match="Empty"):
        dataset([p for p, _ in pairs()])
