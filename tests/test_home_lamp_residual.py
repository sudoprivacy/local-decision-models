import numpy as np
import pytest
from home_lamp_residual import fit_residual
from home_power_speech_probe import margins


def fixture():
    anchors = np.repeat(np.array([[1., 0, 0], [-1., 0, 0], [1., 0, 0]])[:, None, :], 3, axis=1)
    new = np.repeat(np.array([[1., 1, 0], [1., -1, 0]])[:, None, :], 3, axis=1)
    prior = tuple((np.zeros(3), np.array([k, 0., 0.])) for k in (0.4, 0.3, 0.2))
    return anchors, new, ["uniform", "other"], prior


def test_fits_the_new_direction_without_moving_any_old_margin():
    base, new, labels, first = fixture()
    next_views = fit_residual(base, new, labels, first)
    for row in base:
        np.testing.assert_allclose(margins(row, first), margins(row, next_views), rtol=0, atol=1e-12)
    assert max(margins(new[0], next_views)) < 0 < min(margins(new[1], next_views))
    assert min(margins(new[0], first)) > 0
    np.testing.assert_allclose(first[0][1], [0.4, 0, 0])


def test_no_room_to_update_preserves_existing_predictions():
    base, new, labels, first = fixture()
    locked = np.concatenate([base, new])
    view = fit_residual(locked, new, labels[::-1], first)
    np.testing.assert_allclose(view, first, rtol=0, atol=1e-12)


@pytest.mark.parametrize("key", ["missing", "labels", "counts", "array", "weights", "zero", "inf"])
def test_rejects_invalid_inputs(key):
    base, new, labels, prior = fixture()
    if key == "missing":
        prior = prior[:2]
    elif key == "labels":
        labels[0] = "bad"
    elif key == "counts":
        labels[0] = "other"
    elif key == "array":
        new = new[:, :2]
    elif key == "weights":
        prior[1][1][0] = np.nan
    elif key == "zero":
        base[0] = 0
    elif key == "inf":
        new[0] = np.inf
    with pytest.raises(ValueError):
        fit_residual(base, new, labels, prior)
