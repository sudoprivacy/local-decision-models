import numpy as np
import pytest
from home_lamp_scope_probe import DIRECTION, SCOPE, contrasts, fit, score, split


def test_reserved_text_drops_entire_matched_scope_set():
    train, held = split()
    assert len(train) == 1280 and len(held) == 180
    assert {s for _, _, s in train}.isdisjoint(s for _, _, s in held)
    group = next(contrasts())
    assert tuple(k for k, _, _ in group) == SCOPE
    fewer, same = split(["  " + group[2][2] + "！"])
    assert len(fewer) == len(train) - 5 and set(train) - set(fewer) == set(group)
    assert same == held
    with pytest.raises(ValueError):
        split(t for _, _, t in train)


@pytest.mark.parametrize("labels", [DIRECTION, SCOPE])
def test_projection_uses_views_without_device_records_or_writes(labels):
    x = np.repeat(np.eye(len(labels))[:, None, :], 3, axis=1)
    projections = fit(x, labels, labels)
    for row, label in zip(x, labels, strict=True):
        choices = score(row, projections, labels)
        assert len(choices) == 3 and all(answer == label and margin > 0 for answer, margin in choices)
    with pytest.raises(ValueError):
        fit(x, labels, labels, ridge=0)
    with pytest.raises(ValueError):
        fit(x[:1], labels[:1], labels)
    with pytest.raises(ValueError):
        score(x[0], projections[:2], labels)
    with pytest.raises(ValueError):
        score(x[0, :, :-1], projections, labels)
    with pytest.raises(ValueError):
        score(np.full_like(x[0], np.nan), projections, labels)
    tied = [(c, np.zeros_like(w)) for c, w in projections]
    assert score(x[0], tied, labels) == [(None, 0.)] * 3
