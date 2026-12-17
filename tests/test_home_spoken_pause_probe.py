from collections import Counter

import numpy as np
import pytest
from home_spoken_pause_probe import dataset, pairs, review_single


def test_pause_holdout_excludes_room_names_and_whole_contrast_pairs():
    train, test = dataset([])
    assert Counter(k for k, _ in train) == {"operate": 384, "pause": 384}
    assert Counter(k for k, _ in test) == {"operate": 96, "pause": 96}
    assert set(t for k, t in train).isdisjoint(t for k, t in test)
    direct, pause = next(pairs())
    held, same_test = dataset([" " + direct + "！"])
    assert len(held) == len(train) - 2
    assert {direct, pause}.isdisjoint(t for k, t in held)
    assert same_test == test


def test_empty_training_split_is_not_evidence():
    with pytest.raises(ValueError, match="Empty"):
        dataset([p for p, _ in pairs()])


@pytest.mark.parametrize("action", ["turn_on", "turn_off"])
def test_only_an_unexecuted_single_lamp_can_be_withdrawn(action):
    advice = dict(mode="advice", executed=False, model="test", observed_at="fixture",
                  inference_ms=3, target="desk", action=action, proposed_call={"private": True})
    feature = np.ones((3, 4096))
    yes = (np.zeros(4096), np.ones(4096))
    no = (np.zeros(4096), -np.ones(4096))
    result = review_single(advice, {"desk"}, [feature], [yes, no, yes])
    assert result == dict(mode="advice", executed=False, model="test", observed_at="fixture",
                          inference_ms=3, target=None, action="clarify")
    assert advice["action"] == action and advice["target"] == "desk"
    assert review_single(advice, {"desk"}, [feature], [no, no, yes]) is advice
    with pytest.raises(ValueError, match="aligned"):
        review_single(advice, {"desk"}, [], [yes]*3)
    with pytest.raises(ValueError, match="unexecuted"):
        review_single({**advice, "executed": True}, {"desk"}, [feature], [yes]*3)


@pytest.mark.parametrize("plan", [
    {"target": "group", "action": "turn_on"}, {"target": "desk", "action": "keep"},
    {"target": "panel", "action": "turn_off"}, {"target": "desk", "action": "read"},
    {"target": "desk", "action": "turn_on", "members": ["desk", "other"]},
])
def test_non_single_lamp_results_are_untouched(plan):
    assert review_single(plan, {"desk"}, [], None) is plan
