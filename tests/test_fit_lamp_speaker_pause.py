import numpy as np
import pytest
from fit_lamp_speaker_pause import anchored


def test_keep_parent_when_all_margins_are_met():
    rows = np.asarray([[[-1., 0]] * 3, [[1., 0]] * 3])
    parent = (np.zeros((3, 2)), np.tile([1., 0.], (3, 1)))
    result = anchored(rows, ["operate", "pause"], parent)
    for a, b in zip(parent, result, strict=True):
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)


def test_correction_is_limited_to_the_training_subspace():
    rows = np.asarray([[[-1., 0]] * 3, [[1., 0]] * 3])
    parent = (np.zeros((3, 2)), np.tile([-.05, 3.], (3, 1)))
    center, weights = anchored(rows, ["operate", "pause"], parent)
    np.testing.assert_array_equal(center, parent[0])
    assert np.all(weights[:, 0] > 0)
    assert np.all(weights[:, 1] == 3.)
    assert np.all(parent[1][:, 0] < 0)


@pytest.mark.parametrize("fault", ["scale", "labels", "count", "shape", "parent", "margin"])
def test_no_invalid_paired_fit(fault):
    x = np.ones((2, 3, 5))
    parent = np.zeros((3, 5)), np.ones((3, 5))
    labels = ["operate", "pause"]
    if fault == "scale":
        x[0] = 0
    elif fault == "labels":
        labels[0] = "cancel"
    elif fault == "count":
        x = x[:1]
    elif fault == "shape":
        x = x[:, :2]
    elif fault == "parent":
        parent[0][1, 1] = np.nan
    with pytest.raises(ValueError):
        anchored(x, labels, parent, margin=0 if fault == "margin" else 0.25)


def test_only_training_sides_reach_the_two_fits(monkeypatch):
    import fit_lamp_speaker_pause as probe

    seen = []

    def fit(data, labels):
        seen.append((list(data[:, 0, 0]), len(labels)))
        return [(np.zeros(2), np.ones(2))] * 3

    def regularized(data, labels, parent):
        fit(data, labels)
        return parent

    monkeypatch.setattr(probe, "fit", fit)
    monkeypatch.setattr(probe, "anchored", regularized)
    base = np.broadcast_to(np.arange(1400, dtype=np.float32)[:, None, None], (1400, 3, 4096))
    extra = np.broadcast_to(np.arange(2000, 2384, dtype=np.float32)[:, None, None], (384, 3, 4096))
    names = ["试用灯条甲", "长廊筒灯乙", "试用灯条丙", "长廊筒灯丁"]
    probe.models(names, base, extra, [])
    expected = [*range(960), *range(2000, 2288)]
    assert seen == [(list(range(768)), 768), (expected, 1248), (expected, 1248)]
    with pytest.raises(ValueError, match="Incomplete"):
        probe.models(names, base[:-1], extra, [])
    assert len(seen) == 3
