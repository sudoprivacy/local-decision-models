import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_power_purpose_probe as probe


def test_disjoint_training_and_frozen_evaluation():
    held = probe.unique(probe.withheld())
    assert Counter(k for k, _ in held) == {"on": 20, "off": 20, "other": 40, "hold": 40}
    train = probe.partition([("unseen", k, t) for k, t in held])
    assert Counter(k for k, _ in train) == {"on": 144, "off": 144, "hold": 288, "other": 228}
    assert len({t for _, t in train + held}) == len(train) + len(held)
    removed = train[22][1]
    assert probe.partition([("external", 0, removed)]) == [(k, t) for k, t in train if t != removed]
    with pytest.raises(ValueError, match="Insufficient"):
        probe.partition([("external", 0, t) for k, t in train if k == "on"])


@pytest.mark.parametrize("rows", [
    [("on", "a"), ("off", "a")], [("none", "a")], [("on", "  ")], [("off", None)],
])
def test_corrupt_lesson_rejected(rows):
    with pytest.raises(ValueError):
        probe.unique(rows)


def test_four_way_fit_uses_only_training_center_and_ignores_batch_order():
    x = np.eye(4) + np.arange(4)
    original = x.copy()
    readout = probe.fit(x, probe.LABELS, 0.1)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(readout[0], x.mean(axis=0))
    first = probe.classify(x, readout)
    assert tuple(label for label, _ in first) == probe.LABELS
    assert all(gap > 0 for _, gap in first)
    for i, (expected, delta) in enumerate(first):
        (label, gap), = probe.classify(x[i:i + 1], readout)
        assert label == expected and gap == pytest.approx(delta)
    assert [label for label, _ in probe.classify(x[::-1], readout)] == list(reversed(probe.LABELS))


@pytest.mark.parametrize("ridge", [0, -1, np.inf, np.nan])
def test_invalid_regularization_rejected(ridge):
    with pytest.raises(ValueError):
        probe.fit(np.eye(4), probe.LABELS, ridge)


@pytest.mark.parametrize("x,labels", [
    (np.zeros((4, 3)), probe.LABELS), (np.eye(3), probe.LABELS), (np.ones(4), probe.LABELS),
    (np.eye(4), ("on", "on", "off", "other")), (np.full((4, 4), np.nan), probe.LABELS),
])
def test_malformed_fit_rejected(x, labels):
    with pytest.raises(ValueError):
        probe.fit(x, labels, 0.1)


def test_invalid_score_or_tie_cannot_select_an_action():
    projection = np.zeros((4, 4))
    readout = (np.zeros(4), projection)
    assert probe.classify([np.ones(4)], readout) == [(None, 0.0)]
    with pytest.raises(ValueError):
        probe.classify([np.zeros(4)], readout)
    with pytest.raises(ValueError):
        probe.classify([np.ones(4)], (np.zeros(4), np.eye(4, 3)))
    projection[0, 0] = np.nan
    with pytest.raises(ValueError):
        probe.classify([np.ones(4)], readout)
