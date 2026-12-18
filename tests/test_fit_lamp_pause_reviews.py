from collections import Counter

import numpy as np
import pytest
from fit_lamp_pause_reviews import examples, train

NAMES = ["测试灯条1", "展厅灯", "测试灯条2", "模拟射灯"]


def test_original_order_and_paired_withdrawals():
    rows = examples(NAMES)
    assert Counter(group for group, _, _ in rows) == dict(base=768, add=192, historical=192, new=128, office=120)
    for direct, withdrawn in zip(rows[-120::2], rows[-119::2], strict=True):
        assert direct[1] == "operate" and withdrawn[1] == "pause" and withdrawn[2].startswith(direct[2])


def test_training_boundaries_and_invalid_feature_inputs(monkeypatch):
    rows = examples(NAMES)
    features = np.broadcast_to(np.arange(len(rows))[:, None, None], (len(rows), 3, 4096))
    ends = []

    def record(values, labels):
        ends.append((values[-1, 0, 0], len(labels)))
        return [(np.zeros(2), np.ones(2))] * 3

    monkeypatch.setattr("fit_lamp_pause_reviews.fit", record)
    train(NAMES, features, rows)
    assert ends == [(767, 768), (959, 960)]
    with pytest.raises(ValueError, match="identity"):
        train(NAMES, features, rows[::-1])
    with pytest.raises(ValueError, match="triple"):
        train(NAMES, features[:-1], rows)
    assert len(ends) == 2
