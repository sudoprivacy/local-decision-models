from collections import Counter
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest
from evaluate_family_review import aggregate, run
from home_family_review_cases import TEST, TRAIN, assert_disjoint, challenge_cases, normalized, training_cases


def test_partitions_are_disjoint_in_text_and_device_names():
    train, held = list(training_cases()), list(challenge_cases())
    assert_disjoint(train, held)
    assert len(train) == 704 and len(held) == len({normalized(r[2]) for r in held}) == 108
    assert not set(TRAIN) & set(TEST)
    for rows, names, excluded in ((train, TRAIN, TEST), (held, TEST, TRAIN)):
        for _, _, text in rows:
            assert sum(name in text for name in names) == 1
            assert not any(name in text for name in excluded)
            assert "{}" not in text
        labels = Counter((x, d) for x, d, _ in rows)
        assert labels.keys() == {*product(("only", "all", "except"), ("on", "off")), ("hold", "hold")}
        for scope in ("only", "all", "except"):
            assert labels[scope, "on"] == labels[scope, "off"]


def test_detect_equivalent_or_repeated_training_text():
    a = ("only", "on", "開 Ａ 1")
    b = ("hold", "hold", "開a１")
    for train, test in [([a], [b]), ([a, a], list(challenge_cases())), ([], [b]), ([a], [])]:
        with pytest.raises(ValueError):
            assert_disjoint(train, test)


def test_scope_direction_and_missing_are_distinct():
    cases = [("only", "on", "a"), ("only", "off", "b"), ("hold", "hold", "c"),
             ("except", "on", "d"), ("all", "off", "e"), ("hold", "hold", "f")]
    votes = ["only/off", "only/off", None, "only/on", "all/off", "hold/hold"]
    assert aggregate(cases, votes) == {
        "named": 2, "control": 4, "named_exact": 1, "wrong_direction": 1, "control_exact": 2,
        "control_abstain": 1, "false_named": 1,
    }
    for bad in [votes[:-1], ["unknown"] * 6, votes + [None]]:
        with pytest.raises(ValueError):
            aggregate(cases, bad)
    with pytest.raises(ValueError):
        aggregate([], [])


def test_train_precedes_evaluation_and_private_outputs_are_not_overwritten(tmp_path):
    train, held = list(training_cases()), list(challenge_cases())
    requests = []
    frozen = tmp_path / "weights.npz"

    def capture(scorer, text, indices):
        assert indices == (16, 24)
        requests.append(text)
        return np.zeros((3, 3, 4096), np.float32), "unused", 7

    def train_model(rows, labels):
        assert requests == [r[2] for r in train]
        assert labels == [r[:2] for r in train]
        assert len(rows) == len(train)
        return {"w": np.ones(1)}

    with (patch("home_lamp_layer_capture.collect_layers", capture),
          patch("home_lamp_layer_training.fit_review", train_model),
          patch("home_lamp_layer_review.load_review", return_value={"w": np.ones(1)}),
          patch("home_lamp_layer_review.review_layers", return_value=None)):
        report = run(None, frozen)
        assert report["training"] == 704 and report["evaluation"]["named_abstain"] == 36
        assert requests == [r[2] for r in train + held]
        assert all(text not in str(report) for text in requests)
        with pytest.raises(FileExistsError):
            run(None, frozen)
