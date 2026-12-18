from collections import Counter

import pytest
from home_family_review_cases import normalized
from home_lamp_request_contrasts import TEST_NAMES, TEST_PARTS, TRAIN_NAMES, TRAIN_PARTS, samples
from home_power_question_pairs import expand, pairs


def test_balanced_paired_inputs_and_unseen_names():
    prior = [t for held in (True, False) for _, t in expand(pairs(held))]
    train, held = samples(prior)
    assert (len(train), len(held)) == (480, 128)
    assert len({normalized(t) for _, _, t in train + held}) == 608
    for rows, names, excluded in ((train, TRAIN_NAMES, TEST_NAMES + TEST_PARTS),
                                  (held, TEST_NAMES, TRAIN_NAMES + TRAIN_PARTS)):
        counts = Counter((k, label) for k, label, _ in rows)
        assert {k for k, _ in counts} == {"wording", "part", "extra", "report", "delay"}
        for (kind, label, direct), (kind2, label2, other) in zip(rows[::2], rows[1::2], strict=True):
            assert kind == kind2 and (label, label2) == ("uniform", "other")
            assert sum(name in direct and name in other for name in names) == 1
            assert all(s not in direct and s not in other for s in excluded)


def test_overlap_is_checked_on_either_side_before_training():
    train, held = samples([])
    for text in (train[0][2], held[-1][2], train[21][2].replace("2", " ２ ")):
        with pytest.raises(ValueError, match="Duplicate"):
            samples([text])
