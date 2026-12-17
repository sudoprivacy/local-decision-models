from copy import deepcopy

import numpy as np
import pytest
from home_action_completeness import reject_one_step, review_channel_advice, review_contact_speech
from home_channel_task_probe import fit, samples
from home_power_veto import AttributedPower


def test_balanced_and_disjoint_and_never_train_on_reserved():
    train, held = samples()
    assert (len(train), len(held)) == (512, 160)
    assert len({t for _, t in train + held}) == 672
    for split in (train, held):
        assert sum(label == "single" for label, _ in split) == len(split) // 2
        with pytest.raises(ValueError):
            samples([split[-1][1]])


@pytest.mark.parametrize("action", ["close_contact", "open_contact"])
@pytest.mark.parametrize("scope", [
    {"target": "panel", "room_contact": {"channel": 2, "before": False, "goal": True}},
    {"target": "group", "group": "panels", "members": ["a", "b"]},
])
def test_contact_attribution_only_withdraws_an_existing_proposal(action, scope):
    values = np.ones((3, 4096))
    model = AttributedPower((), np.zeros_like(values), values)
    meta = dict(mode="advice", model="test", executed=False, inference_ms=8, observed_at="sample")
    proposal = dict(meta, **scope, action=action)
    original = deepcopy(proposal)
    features = -values
    features[2] *= -1
    assert review_contact_speech(proposal, [features], model) is proposal
    features[0] *= -1
    assert review_contact_speech(proposal, [features], model) == dict(meta, action="clarify", target=None)
    assert original == proposal
    for batch in ([], [features, features], [features[:2]]):
        with pytest.raises(ValueError):
            review_contact_speech(proposal, batch, model)
    with pytest.raises(ValueError):
        review_contact_speech(proposal, [features], None)
    with pytest.raises(ValueError):
        review_contact_speech({**proposal, "executed": True}, [features], model)


@pytest.mark.parametrize("action", ["read", "clarify", "hold", "turn_on", "dim", "run_scene"])
def test_contact_attribution_does_not_touch_other_decisions(action):
    other = {"action": action}
    assert review_contact_speech(other, [], None) is other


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


@pytest.mark.parametrize("action", ["turn_on", "turn_off"])
@pytest.mark.parametrize("group", [True, False])
def test_lamp_veto_only_abstains_and_discards_indexed_members(action, group):
    from home_action_completeness import review_lamp_advice

    x = np.ones((3, 4096))
    views = fit(np.stack([-x, x]), ["single", "other"])
    plan = {"mode": "advice", "target": "group" if group else "a", "action": action, "model": "test",
            "observed_at": "synthetic", "inference_ms": 22, "executed": False}
    if group:
        plan.update(members=["a", "b"], group="synthetic")
    before = deepcopy(plan)
    veto = review_lamp_advice(plan, [x], views)
    assert veto["action"] == "clarify" and veto["target"] is None and not veto["executed"]
    assert "members" not in veto and "group" not in veto and plan == before
    assert review_lamp_advice(plan, [-x], views) is plan
    for other in ("open_contact", "keep", "close_contact", "dim", "run_scene", "future_rule", "read"):
        keep = {**plan, "action": other}
        assert review_lamp_advice(keep, [], views) is keep
    with pytest.raises(ValueError):
        review_lamp_advice(plan, [], views)
    with pytest.raises(ValueError):
        review_lamp_advice({**plan, "executed": True}, [x], views)
