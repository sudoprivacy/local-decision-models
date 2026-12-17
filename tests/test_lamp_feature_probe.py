from collections import Counter

import pytest
from home_lamp_feature_probe import fit, fixtures, transfer, would_abstain


def test_held_pairs_are_disjoint_and_balanced():
    train, review = fixtures(())
    assert Counter(k for k, _ in train) == {"power": 208, "feature": 208}
    assert Counter(k for k, _ in review) == {"power": 96, "feature": 96}
    assert len({t for _, t in train + review}) == len(train + review)
    for group in (train, review):
        for first, second in zip(group[::2], group[1::2], strict=True):
            assert (first[0], second[0]) == ("power", "feature")
            assert len(first[1]) < len(second[1])
        with pytest.raises(ValueError):
            fixtures([group[-1][1]])


def test_projection_is_a_warning_only_and_validates_input():
    np = pytest.importorskip("numpy")
    row = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    projection = fit(np.stack([-row, row]), ["power", "feature"])
    assert would_abstain(row, projection)
    assert not would_abstain(-row, projection)
    with pytest.raises(ValueError):
        fit(np.stack([-row, row]), ["power", "other"])
    with pytest.raises(ValueError):
        fit(np.stack([-row, row, row]), ["power", "feature", "feature"])


def test_new_training_keeps_prior_training_and_held_rows_without_using_transfer_cases():
    fresh = list(transfer())
    assert Counter(label for label, _ in fresh) == {"power": 60, "feature": 60}
    reserved = {text for _, text in fresh}
    assert len(reserved) == 120
    prior, unseen = fixtures(reserved)
    new, seen = fixtures(reserved, include_named_features=True)
    assert new[:len(prior)] == prior and seen == unseen
    assert Counter(label for label, _ in new) == {"power": 416, "feature": 416}
    assert not {text for _, text in new + seen} & reserved
