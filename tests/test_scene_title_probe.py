import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_title_pairs import challenge, training, validate
from scene_title_probe import CLASSES, agree, fit, predict


def test_frozen_title_splits():
    train, test = training(), challenge()
    validate(train, test)
    assert len(train) == 336 and len(test) == 174
    assert Counter(row[0] for row in train) == dict(zip(CLASSES, (96, 72, 72, 48, 48), strict=True))
    assert sum(r[0] == "challenge_now" for r in test) == 36
    assert len({t for _, t, _ in train}) == 6 and len({t for _, t, _ in test}) == 3
    for bad in (train[:1], test[:1] * 2, [("x", train[0][1], "问问" + train[0][1])],
                [("x", "名字", "名字名字")], [("x", "名字", "名字")]):
        with pytest.raises(ValueError):
            validate(train, bad)


def test_ridge_is_trained_only_on_training_rows():
    data = np.random.default_rng(93).normal(size=(28, 3, 5, 12)).astype(np.float32)
    labels = list(CLASSES) * 5
    model = fit(data[:25], labels)
    np.testing.assert_array_equal(model[0], data[:25].mean(axis=0))
    expected = predict(data[25:26], model)
    data[26:] *= -1
    np.testing.assert_allclose(expected, predict(data[25:], model)[:1], atol=1e-5)
    np.testing.assert_array_equal(agree(predict(data[:25], model)), [label == CLASSES[0] for label in labels])
    with pytest.raises(ValueError):
        fit(data[:4], labels[:4])
    with pytest.raises(ValueError):
        fit(np.zeros_like(data[:25]), labels)
    with pytest.raises(ValueError):
        predict(data[:, :, :2], model)
    data[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        predict(data, model)


@pytest.mark.parametrize("layer", range(3))
@pytest.mark.parametrize("column", range(1, 6))
def test_any_dissent_or_tie_holds_back(layer, column):
    sample = np.zeros((1, 3, 6))
    sample[:, :, [0, 5]] = 1
    assert agree(sample).tolist() == [True]
    sample[0, layer, column] = 0 if column == 5 else 1
    assert agree(sample).tolist() == [False]
    sample[0, layer, column] = np.nan
    with pytest.raises(ValueError):
        agree(sample)
