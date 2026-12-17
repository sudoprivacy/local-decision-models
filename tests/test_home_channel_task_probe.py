from copy import deepcopy

import numpy as np
import pytest
from home_channel_task_probe import fit, reject_one_step, review_channel_advice, samples


def test_balanced_and_disjoint_and_never_train_on_reserved():
    train, held = samples()
    assert (len(train), len(held)) == (512, 160)
    assert len({t for _, t in train + held}) == 672
    for split in (train, held):
        assert sum(label == "single" for label, _ in split) == len(split) // 2
        with pytest.raises(ValueError):
            samples([split[-1][1]])


def test_three_views_only_abstain_with_a_majority():
    x = np.ones((3, 4096))
    views = fit(np.stack([-x, x]), ["single", "other"])
    assert not reject_one_step(-x, views)
    assert reject_one_step(x, views)
    one = -x.copy()
    one[0] *= -1
    plan = {"action": "close_contact", "target": "alias", "room_contact": {"channel": 1},
            "mode": "advice", "observed_at": "synthetic", "model": "test", "inference_ms": 2, "executed": False}
    before = deepcopy(plan)
    assert review_channel_advice(plan, [one], views) is plan
    one[1] *= -1
    stopped = review_channel_advice(plan, [one], views)
    assert stopped["action"] == "clarify" and "room_contact" not in stopped
    assert stopped["target"] is None and plan == before and not stopped["executed"]
    for key, value in [("executed", True), ("mode", "active"), ("target", "group")]:
        with pytest.raises(ValueError):
            review_channel_advice({**plan, key: value}, [one], views)
    with pytest.raises(ValueError):
        review_channel_advice(plan, [], views)
    for skip in ({"action": "read"}, {"action": "turn_on"}, {"action": "close_contact", "members": ["a"]}):
        assert review_channel_advice(skip, [], views) is skip
