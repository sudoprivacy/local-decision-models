import pytest
from home_lamp_group_pause_probe import review_group
from home_power_veto import AttributedPower

DEVICES = [dict(label=key, product_type=3) for key in ("one", "two", "three")] + [dict(label="motor", product_type=9)]
BASE = dict(mode="advice", model="test", executed=False, observed_at="test", inference_ms=20,
            target="group", members=["two", "one"], action="turn_off", proposed_call={"node": 1})


@pytest.mark.parametrize("action", ["turn_on", "turn_off"])
def test_group_pause_drops_members_without_ever_adding_an_action(action):
    np = pytest.importorskip("numpy")
    matrix = np.ones((3, 4096))
    model = AttributedPower((), None, None, (np.zeros_like(matrix), matrix))
    advice = {**BASE, "action": action}
    assert review_group(advice, [-matrix], model, DEVICES) is advice
    assert review_group(advice, [matrix], model, DEVICES) == dict(
        mode="advice", model="test", executed=False, observed_at="test", inference_ms=20,
        action="clarify", target=None)
    assert advice == {**BASE, "action": action}
    for features in ([], [matrix, matrix]):
        with pytest.raises(ValueError, match="capture"):
            review_group(advice, features, model, DEVICES)


@pytest.mark.parametrize("change", [
    {"members": []}, {"members": ["one"]}, {"members": ["two", "two"]}, {"members": ["one", "motor"]},
    {"members": ["one", "missing"]}, {"members": "one"}, {"executed": True}, {"mode": "other"},
])
def test_invalid_group_is_never_silently_rewritten(change):
    with pytest.raises(ValueError):
        review_group({**BASE, **change}, [], None, DEVICES)


@pytest.mark.parametrize("change", [{"action": "hold"}, {"action": "dim"}, {"target": "one"}])
def test_non_group_proposals_are_out_of_scope(change):
    advice = {**BASE, **change}
    assert review_group(advice, [], None, DEVICES) is advice
