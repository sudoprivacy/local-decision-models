import numpy as np
import pytest
from home_lamp_feature_probe import fixtures, transfer
from home_lamp_function_pairs import supplement
from home_lamp_object_contrasts import fit_joint, functional, split
from home_power_purpose_probe import normalized
from home_power_speech_probe import margins


def test_separate_names_and_wording():
    previous = [text for _, text in transfer()]
    fit, held = fixtures(previous, include_named_features=True)
    previous.extend(t for k, t in fit + held)
    extra, test = supplement(previous)
    previous.extend(t for k, t, name in extra + test)
    additions, challenge = split(previous)
    assert len(fit + extra + additions) == 1552
    assert len(challenge) == 128
    assert {n for _, _, n in additions}.isdisjoint(n for _, _, n in challenge)
    assert len({q for _, q, n in additions + challenge}) == 448
    for pair in (additions, challenge):
        for positive, negative in zip(pair[::2], pair[1::2], strict=True):
            assert positive[2] == negative[2]
            assert positive[0] == "power" and negative[0] == "feature"
            assert positive[1].count(positive[2]) == negative[1].count(negative[2]) == 1
        with pytest.raises(ValueError):
            split([pair[-1][1]])


def test_joint_views_match_regularized_primal_solution_on_unseen_turns():
    rng = np.random.default_rng(243)
    x = rng.normal(size=(40, 3, 4))
    views = fit_joint(x, ["power", "feature"] * 20)
    center = x.mean(axis=0)
    def joined(batch):
        return np.concatenate([normalized(batch[:, i], c) for i, c in enumerate(center)], axis=1) / np.sqrt(3)
    a = joined(x)
    expected = np.linalg.solve(a.T @ a + 0.1 * np.eye(12), a.T @ np.tile([-1., 1.], 20))
    test = rng.normal(size=(7, 3, 4))
    for row, value in zip(test, joined(test) @ expected, strict=True):
        parts = margins(row, views)
        assert np.mean(parts) == pytest.approx(value, abs=1e-10)
        assert functional(parts) == (value > 0)
    assert not functional([1, -1, 0])


def test_joint_rejects_malformed_inputs():
    rng = np.random.default_rng(50)
    x = rng.normal(size=(4, 3, 6))
    for bad in (["power", "feature"], ["power", "feature", "feature", "feature"], ["power", "other"] * 2):
        with pytest.raises(ValueError):
            fit_joint(x, bad)
    for broken in (x[:, :2], x[:, 0], x * np.nan):
        with pytest.raises(ValueError):
            fit_joint(broken, ["power", "feature"] * 2)
    for bad in ([0., 1.], [1., 1., float("nan")]):
        with pytest.raises(ValueError):
            functional(bad)
