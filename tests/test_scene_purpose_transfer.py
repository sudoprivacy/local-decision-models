import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scene_purpose_transfer as p


def test_crossed_titles_and_held_out_clauses():
    a, b = p.paired_splits()
    assert (len(a), len(b)) == (366, 120)
    assert {v[1] for v in a}.isdisjoint(v[1] for v in b)
    assert {v[2].replace(v[1], "") for v in a}.isdisjoint(v[2].replace(v[1], "") for v in b)
    for rows in (a, b):
        for name in {t for _, t, _ in rows}:
            assert sum(k == "now" and t == name for k, t, _ in rows) == (15 if rows is a else 12)


def fixture():
    rows = p.make_set(("甲", "乙", "丙"), {"now": ("执行{}",), "other": ("查询{}",),
                                         "partial": ("只开{}里的灯",), "version": ("{}备份",)})
    x = np.random.default_rng(4).normal(size=(len(rows), 3, 5, 24)).astype(np.float32)
    return rows, x


def test_residual_removes_between_title_means_from_all_scores():
    rows, x = fixture()
    old = x.copy()
    model = p.fit(x, rows, remove_title=True)
    center, weights = model
    views = p._normalize(x, center)
    scores = np.einsum("nld,ldc->nlc", views, weights)
    means = scores.reshape(3, 4, 3, 5).mean(axis=1)
    assert np.max(np.abs(means - means.mean(axis=0))) < 1e-5
    assert p.votes(x, model).all(axis=1).tolist() == [k == "now" for k, _, _ in rows]
    np.testing.assert_array_equal(x, old)


def test_no_projection_reproduces_the_existing_ridge_readout():
    from compare_scene_grounding import compile_readout

    rows, x = fixture()
    a, b = p.fit(x, rows, remove_title=False)
    c, d = compile_readout(x, [row[0] for row in rows])
    np.testing.assert_allclose(a, c)
    np.testing.assert_allclose(b, d, atol=1e-6)


def test_reject_incomplete_split_or_invalid_model():
    rows, x = fixture()
    for other in (rows[:-1], rows[:-1] + [rows[0]], rows[:-1] + [("now", "甲", "甲甲")]):
        with pytest.raises(ValueError):
            p.fit(x[:len(other)], other, remove_title=True)
    a, b = p.fit(x, rows, remove_title=True)
    with pytest.raises(ValueError):
        p.votes(x, (a, b[:2]))
    b[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        p.votes(x, (a, b))
    with pytest.raises(ValueError):
        p.fit(np.ones_like(x), rows, remove_title=True)


def test_terse_forms_use_new_phrasing_and_new_evaluation_names():
    old, held = p.paired_splits()
    more, fresh = p.short_splits()
    assert len(more) == 324 and len(fresh) == 138
    assert sum(k == "now" for k, _, _ in fresh) == 48
    assert {v[1] for v in old} == {v[1] for v in more}
    assert {v[1] for v in old + held}.isdisjoint(v[1] for v in fresh)
    assert {v[2].replace(v[1], "") for v in old + more}.isdisjoint(
        v[2].replace(v[1], "") for v in held + fresh
    )
    rows = old + more
    x = np.random.default_rng(5).normal(size=(len(rows), 3, 5, 4))
    assert p.votes(x[:7], p.fit(x, rows, remove_title=True)).shape == (7, 3)
