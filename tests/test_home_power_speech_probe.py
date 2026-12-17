import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_power_speech_probe as probe


def test_balanced_and_disjoint_phrasing():
    training = probe.training_rows([])
    evaluation = list(probe.contrasts(held=True))
    assert Counter(t for t, _ in training) == {"relay": 192, "direct": 192}
    assert Counter(t for t, _ in evaluation) == {"relay": 80, "direct": 80}
    assert len(set(text for _, text in training + evaluation)) == 544
    with pytest.raises(ValueError, match="disjoint"):
        probe.training_rows([training[-1][1]])


def test_views_are_distinct_and_label_orientation_is_explicit():
    rows = np.array([[[1., 0.], [0., 1.], [-2., 4.]], [[-1., 0.], [0., -1.], [2., -4.]]])
    fit = probe.fit(rows, ["direct", "relay"])
    assert all(v < 0 for v in probe.margins(rows[0], fit))
    assert all(v > 0 for v in probe.margins(rows[1], fit))
    mixed = np.stack([rows[0, 0], rows[1, 1], rows[0, 2]])
    assert [v > 0 for v in probe.margins(mixed, fit)] == [False, True, False]
    with pytest.raises(ValueError):
        probe.margins(mixed, fit[:2])
    with pytest.raises(ValueError):
        probe.margins(np.full_like(mixed, np.nan), fit)
    with pytest.raises(ValueError):
        probe.margins(mixed, [(c, np.full_like(w, np.nan)) for c, w in fit])


@pytest.mark.parametrize("labels", [["relay"], ["relay", "direct", "relay"], ["direct", "err"]])
def test_fit_rejects_unusable_training_set(labels):
    with pytest.raises(ValueError):
        probe.fit(np.ones((len(labels), 3, 8)), labels)


def test_fit_rejects_invalid_views():
    for data in (np.empty((2, 2, 32)), np.zeros((2, 3, 16)), np.full((2, 3, 16), np.nan)):
        with pytest.raises(ValueError):
            probe.fit(data, ["direct", "relay"])


def test_two_positive_views_are_required_to_flag_speech():
    assert probe.flags_reported([0.01, -1, 0.02])
    assert not probe.flags_reported([2, -0.2, 0])
    for values in ([0.1, 0.2], [0, np.inf, 1], [1, 1, np.nan]):
        with pytest.raises(ValueError):
            probe.flags_reported(values)
