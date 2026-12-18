import numpy as np
import pytest
from home_lamp_attribution_training import fit_bundle, fit_context
from home_power_speech_probe import margins


def _rows(n, context):
    labels = ["uniform", "other"] * n
    x = np.zeros((2*n, 3, 3, 4))
    x[:, :, :, 0] = context
    x[::2, :, :, 1] = -1
    x[1::2, :, :, 1] = 1
    x[:, :, :, 2] = np.arange(3)[None, :, None]
    x[:, :, :, 3] = np.arange(3)[None, None, :]
    return x, labels


def test_unequal_sizes_separate_speaker_context_from_operation_and_preserve_slot_order():
    a, b = _rows(9, -1), _rows(2, 1)
    weights = fit_bundle(*a, *b)
    assert len(weights) == 18
    for layer in range(3):
        for j in range(3):
            center, _ = weights[layer*3+j]
            np.testing.assert_allclose(center, [0, 0, layer, j], atol=1e-14)
        for group, rows in enumerate([a[0], b[0]]):
            for i, row in enumerate(rows[:, layer]):
                ctx = margins(row, weights[3*layer:3*layer+3])
                task = margins(row, weights[9+3*layer:12+3*layer])
                assert all((v > 0) == bool(group) for v in ctx)
                assert all((v > 0) == bool(i % 2) for v in task)


def test_invalid_features_and_unbalanced_subsets_are_rejected():
    a, labels = _rows(3, -1)
    b, more = _rows(1, 1)
    for bad in (a[:0], a[:, 1:], a[:, :, :1], a[:, :, :, :2], a * np.nan):
        with pytest.raises(ValueError):
            fit_bundle(bad, labels, b, more)
    with pytest.raises(ValueError):
        fit_bundle(a, labels, b, ["other", "other"])
    with pytest.raises(ValueError):
        fit_context(a[:, 0], b[:0, 0])
