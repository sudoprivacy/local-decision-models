from collections import Counter

import pytest
from home_colloquial_pause import TEST_NAMES, TRAIN_NAMES, dataset
from home_spoken_pause_probe import dataset as original


def test_balanced_colloquial_holdout():
    baseline, held = original([])
    train, test = dataset(text for _, text in baseline + held)
    assert Counter(label for label, _ in train) == {"operate": 128, "pause": 128}
    assert Counter(label for label, _ in test) == {"operate": 64, "pause": 64}
    assert not set(TRAIN_NAMES) & set(TEST_NAMES)
    for cases, names in ((train, TRAIN_NAMES), (test, TEST_NAMES)):
        for supported, interrupted in zip(cases[::2], cases[1::2], strict=True):
            assert supported[0] == "operate" and interrupted[0] == "pause"
            assert sum(name in supported[1] and name in interrupted[1] for name in names) == 1


@pytest.mark.parametrize("index", (0, 1))
def test_reject_overlapping_evaluation(index):
    message = dataset()[index][-1][1]
    with pytest.raises(ValueError, match="Overlapping"):
        dataset(["。 " + message + "！"])
