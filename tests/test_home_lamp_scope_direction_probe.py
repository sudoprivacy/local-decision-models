from collections import Counter

import numpy as np
import pytest
from home_lamp_scope_direction_probe import fit, identity, partition, vote


def test_new_names_and_wordings_stay_out_of_training():
    train, held = partition([])
    assert Counter(s for s, _, _ in train) == {"only": 280, "all": 132, "hold": 450, "except": 160}
    assert Counter(s for s, _, _ in held) == {"only": 64, "all": 24, "hold": 104, "except": 32}
    for group in (train, held):
        assert all((s == "hold") == (d == "hold") for s, d, _ in group)
        assert len({identity(t) for _, _, t in group}) == len(group)
    assert ("only", "on", "开厨房吊灯跟鞋柜灯这两个") in train
    assert ("hold", "hold", "厨房吊灯开，鞋柜灯关") in train
    for name in ("水吧照明", "床脚灯3", "浴室镜灯", "角落那盏落地灯"):
        assert not any(name in t for _, _, t in train)
        assert any(name in t for _, _, t in held)
    for group in (train, held):
        with pytest.raises(ValueError, match="Overlapping"):
            partition(["  " + group[-1][2] + "。"])


def test_separate_views_must_agree_on_the_same_label():
    features = np.eye(3)
    labels = ["only/on", "except/off", "hold/hold"]
    models = [fit(features, labels)] * 3
    for i, label in enumerate(labels):
        assert vote(features[[i, i, (i + 1) % 3]], models) == label
    assert vote(features, models) == "unknown"
    center, weights, classes = models[0]
    tie = (center, np.zeros_like(weights), classes)
    assert vote(features[[0, 0, 0]], [tie, tie, models[0]]) == "unknown"
    with pytest.raises(ValueError, match="Three views"):
        vote(features[:2], models)
    with pytest.raises(ValueError, match="features"):
        vote([center] * 3, models)
    with pytest.raises(ValueError, match="features"):
        vote(features * np.nan, models)


@pytest.mark.parametrize("values, labels, ridge", [
    (np.ones((2, 3)), ["on", "off"], 0.1),
    (np.eye(2), ["on", "off"], 0),
    (np.eye(2), ["on", "on"], 0.1),
    (np.eye(2), ["on", "off", "hold"], 0.1),
    (np.eye(2) * np.nan, ["on", "off"], 0.1),
])
def test_invalid_training_rows_fail_explicitly(values, labels, ridge):
    with pytest.raises(ValueError):
        fit(values, labels, ridge)
