import numpy as np
import pytest
from home_named_scene_timing import HOLDOUT, TEST_TITLES, TRAIN_TITLES, normalized, partition, samples
from score_named_scene_timing import agreement, estimate, report


def test_whole_templates_and_names_are_disjoint():
    train, test = partition([])
    assert (len(train), len(test)) == (882, 168)
    assert set(x[0] for x in train).isdisjoint(x[0] for x in test)
    assert set(x[2] for x in train).isdisjoint(x[2] for x in test)
    retained, _ = partition([("例子场景", "把例子场景执行了！")])
    assert len(retained) == len(train) - len(TRAIN_TITLES)
    assert all(x[0] != normalized("把{}执行了") for x in retained)
    assert test == list(samples(HOLDOUT, TEST_TITLES))


@pytest.mark.parametrize("title,text", [("甲", "乙"), ("甲", "甲和甲"), ("", "甲"),
                                         (TRAIN_TITLES[0], "开" + TRAIN_TITLES[0])])
def test_invalid_reservations(title, text):
    with pytest.raises(ValueError):
        partition([(title, text)])


def test_readout_cannot_relabel_a_disagreement_as_an_action():
    assert agreement(["now", "later", "other", "unknown"], ["passive", "now", "now", "now"]) == ["unknown"] * 4
    assert agreement(["now", "later", "other"], ["now", "passive", "passive"]) == ["now", "later", "other"]
    with pytest.raises(ValueError):
        agreement(["now"], [])


def test_training_ignores_all_heldout_rows_and_keeps_unknown_for_no_majority():
    labels = ["now", "later", "other"] * 2
    x = np.broadcast_to(np.tile(np.eye(3), (3, 1))[:, None, None, :], (9, 4, 3, 3)).copy()
    assert estimate(x, labels) == labels[:3]
    x[-1, 1] = x[0, 1]
    x[-1, 2] = x[1, 2]
    assert estimate(x, labels) == ["now", "later", "unknown"]
    with pytest.raises(ValueError):
        estimate(x[:6], labels)
    with pytest.raises(ValueError):
        estimate(x[:, :3], labels)
    with pytest.raises(ValueError):
        estimate(x, ["now", "other"])
    x[-1, 2, 0, 0] = np.nan
    with pytest.raises(ValueError):
        estimate(x, labels)


def test_historic_non_immediate_does_not_imply_schedule_requested():
    r = report(["negative", "negative", "negative", "later", "other"], ["now", "unknown", "later", "now", "later"])
    assert r["negative"] == dict(now=1, later=1, other=0, unknown=1)
    assert r["other"]["later"] == 1 and r["later"]["now"] == 1
    with pytest.raises(ValueError):
        report(["now"], [])
    with pytest.raises(ValueError):
        report(["negative"], ["negative"])
