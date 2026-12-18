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


def test_requested_group_review_requires_withdrawal_weights():
    from types import SimpleNamespace

    from home_decision_provider import Scorer

    with pytest.raises(ValueError, match="pinned pause projections"):
        Scorer(SimpleNamespace(review_group_pause=True))


@pytest.mark.parametrize("enabled", [False, True])
def test_group_review_uses_the_one_existing_capture(monkeypatch, enabled):
    from types import SimpleNamespace

    import home_power_veto
    import home_room_request_purpose
    from home_decision_provider import Scorer

    np = pytest.importorskip("numpy")
    matrix = np.ones((3, 4096))
    scorer = object.__new__(Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, review_group_pause=enabled)
    scorer.power_veto = AttributedPower((), None, None, (np.zeros_like(matrix), matrix))

    def candidate(*args, **kwargs):
        return {key: BASE[key] for key in ("target", "members", "action", "inference_ms")}

    def record(advice, features, *args):
        assert features == []
        features.append(matrix)
        return advice

    monkeypatch.setattr(home_room_request_purpose, "select_purpose_action", candidate)
    monkeypatch.setattr(home_power_veto, "review_power", record)
    result = scorer.observed_room("全部关，等一下先别关", {
        "devices": DEVICES, "observed_at": "test", "completed_power_changes": [], "latest_change": None})
    assert result["executed"] is False
    assert result["inference_ms"] == BASE["inference_ms"]
    if enabled:
        assert result["action"] == "clarify" and result["target"] is None and "members" not in result
    else:
        assert result["action"] == "turn_off" and result["target"] == "group" and result["members"] == BASE["members"]
