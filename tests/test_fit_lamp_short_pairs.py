import numpy as np
import pytest
from fit_lamp_short_pairs import fit


def fixture():
    eye = np.eye(3)
    labels = ["power", "feature"]
    base = np.repeat(np.array([-eye[0], eye[0]])[:, None, :], 3, axis=1)
    examples = np.repeat(np.array([eye[2] - eye[1], eye[2] + eye[1]])[:, None, :], 3, axis=1)
    views = [(np.zeros(3), eye[0].copy()) for _ in range(3)]
    return base, labels, examples, labels, views


@pytest.mark.parametrize("pairwise", [False, True])
def test_learns_object_difference_without_moving_orthogonal_baseline(pairwise):
    old, labels, new, kinds, views = fixture()
    original = np.asarray(views).copy()
    result = fit(old, labels, new, kinds, views, pairwise=pairwise)
    assert np.array_equal(views, original)
    for (center, w), (c, prior) in zip(result, views, strict=True):
        assert np.array_equal(center, c) and not np.shares_memory(center, c)
        assert w[0] == prior[0] and w[1] > 0 and abs(w[2]) < 1e-12


def test_feature_shared_by_both_requests_is_removed_only_in_pairwise_design():
    old, labels, new, kinds, views = fixture()
    new[:, :, 0] = 1
    a = fit(old, labels, new, kinds, views, pairwise=True)
    b = fit(old, labels, new, kinds, views, pairwise=False)
    assert all(w[0] == 1 and w[2] == 0 for _, w in a)
    assert all(w[0] < 1 and w[2] < 0 for _, w in b)


def test_reject_ambiguous_training_and_invalid_readouts():
    old, labels, new, kinds, views = fixture()
    for bad in (kinds[::-1], kinds[:1], ["power", "power"]):
        with pytest.raises(ValueError):
            fit(old, labels, new, bad, views, pairwise=True)
    with pytest.raises(ValueError, match="separate"):
        fit(old, labels[::-1], new, kinds, views, pairwise=True)
    with pytest.raises(ValueError, match="three-view"):
        fit(old, labels, new[:, :2], kinds, views, pairwise=True)
    views[0][1][1] = np.nan
    with pytest.raises(ValueError, match="projections"):
        fit(old, labels, new, kinds, views, pairwise=False)
