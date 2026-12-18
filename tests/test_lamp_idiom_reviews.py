import numpy as np
import pytest
from fit_lamp_idiom_reviews import adjust, disagreement_counts, fit_reviews
from home_lamp_idiom_cases import contrasts, disjoint


def test_holds_out_rooms_and_balanced_families():
    from collections import Counter

    train, held = (list(contrasts(k)) for k in (False, True))
    disjoint(train, held)
    for rows, n in ((train, 6), (held, 3)):
        assert len(set(rows)) == n*72
        groups = Counter((lamp, kind, direction) for lamp, _, kind, direction in rows)
        assert len(groups) == 6*n and set(groups.values()) == {12}
    with pytest.raises(ValueError, match="duplicate"):
        disjoint(train, held, [held[0]])
    with pytest.raises(ValueError, match="separate"):
        disjoint(train, held, [(train[0][0], "请打开"+train[0][0], "power", "on")])


def fixture():
    np_random = np.random.default_rng(1)
    base = np_random.normal(size=(1, 4, 3, 7))
    x = np.concatenate([-base, base, base])
    models = [[(np.zeros(7), -a.copy()) for a in b] for b in base[0]]
    return x, ["power", "feature", "compound"], models


def test_adjust_preserves_centers_and_uses_separate_contrasts():
    x, labels, models = fixture()
    for row in models:
        for _, weight in row:
            weight[:] = 0
            weight.setflags(write=False)
    updated = list(fit_reviews(x, labels, models))
    assert disagreement_counts(x, labels, updated) == {"power": [0, 0, 0], "feature": 0, "compound": 0}
    for j, group in enumerate(updated):
        for k, (center, weight) in enumerate(group):
            assert not center.any() and not models[j][k][1].any()
            assert center is not models[j][k][0] and (weight @ x[0, j, k]) < 0
    changed = x.copy()
    changed[1, :3] *= -1
    changed[2, 3] *= -1
    assert np.array_equal(updated, list(fit_reviews(changed, labels, models)))


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_no_invalid_penalty(bad):
    x, labels, models = fixture()
    with pytest.raises(ValueError, match="positive regularization"):
        adjust(x[:2, 3], labels[:2], models[3], joint=True, penalty=bad)


def test_empty_and_nonfinite_views_fail_closed():
    x, labels, models = fixture()
    with pytest.raises(ValueError, match="balanced"):
        adjust(x[:, 0], labels, models[0])
    with pytest.raises(ValueError, match="four complete"):
        list(fit_reviews(x, labels, models[:3]))
    x[2, 3, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="four complete"):
        list(fit_reviews(x, labels, models))
