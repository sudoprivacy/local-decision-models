from collections import Counter

import numpy as np
import pytest
from home_lamp_layer_contrasts import groups
from home_lamp_layer_score import consensus, kernels, layer_estimates, predict, tally
from home_lamp_scope_direction_probe import fit, vote


def test_holdout_has_fresh_names_and_no_resubstitutions():
    batches = groups([])
    assert [len(x) for x in batches.values()] == [1022, 576, 0, 224, 200]
    fresh = batches["transfer"]
    assert Counter(g for g, _, _ in fresh) == {"only": 60, "all": 20, "except": 30, "hold": 90}
    for lamp in ("楼梯照明", "壁柜下的长灯", "大堂吊灯", "床头阅读灯", "灯箱5"):
        assert all(lamp not in s for g in ("base", "extra", "test") for _, _, s in batches[g])
    for key in ("base", "extra", "test", "transfer"):
        with pytest.raises(ValueError):
            groups([batches[key][0]])


def test_view_kernel_matches_original_readouts_with_unequal_counts():
    rng = np.random.default_rng(41)
    x = rng.standard_normal((35, 3, 12))
    s = ["only"] * 5 + ["except"] * 3 + ["hold"] * 4
    d = ["on", "off"] * 4 + ["hold"] * 4
    scores = layer_estimates(x, s, d, 17)
    for actual, labels in zip(scores, (s, d, [a + "/" + b for a, b in zip(s, d, strict=True)]), strict=True):
        heads = [fit(x[:12, i], labels) for i in range(3)]
        assert list(actual) == [vote(row, heads) for row in x[17:]]
    x[12:17] *= 3
    assert np.array_equal(scores, layer_estimates(x, s, d, 17))


def test_wrong_and_withheld_decisions_are_separate():
    assert tally(["only/on", "only/off", "except/on", "all/on", "hold/hold", "hold/hold"],
                 ["all/on", "only/off", "only/on", "unknown", "only/off", "hold/hold"]) == {
        "correct": 1, "wrong": 2, "skipped": 1, "expanded": 1, "abstained": 1, "false_action": 1}
    assert list(consensus([["only"], ["except"], ["all"]])) == ["unknown"]
    with pytest.raises(ValueError):
        tally(["only/on"], [])
    with pytest.raises(ValueError):
        kernels(np.eye(4), 3, 2)
    with pytest.raises(ValueError):
        kernels(np.ones((3, 4)), 2, 2)
    with pytest.raises(ValueError):
        predict(np.eye(3), np.eye(3), ["on", "off"], 0)
    with pytest.raises(ValueError):
        consensus([["on"], ["off"]])


def test_incomplete_eval_never_leaves_layer_observers(monkeypatch):
    import sys
    from types import SimpleNamespace

    from home_jev_choice_readout import purpose_collector
    from home_lamp_layer_capture import collect_layers

    callbacks = {}
    monkeypatch.setitem(sys.modules, "home_decision_provider", SimpleNamespace(TiedDecision=AssertionError))
    monkeypatch.setitem(sys.modules, "home_room_request_purpose", SimpleNamespace(
        purpose_question=lambda raw: ({"user": raw}, "intent", {0: "now", 1: "later"})))

    def register(key):
        def hook(callback):
            callbacks[key] = callback
            return SimpleNamespace(remove=lambda: callbacks.pop(key))
        return SimpleNamespace(register_forward_hook=hook)

    def fail(state, question, choices, *, purpose, require_full_input):
        assert state["user"] == "请把灯关上" and choices == [0, 1]
        assert purpose and require_full_input
        assert set(callbacks) == {7, 15, 23}
        assert purpose_collector.get() is not None
        raise RuntimeError("simulated inference failure")

    language = SimpleNamespace(layers=[register(i) for i in range(32)])
    model = SimpleNamespace(get_base_model=lambda: SimpleNamespace(model=SimpleNamespace(language_model=language)))
    with pytest.raises(RuntimeError, match="simulated inference"):
        collect_layers(SimpleNamespace(engine=SimpleNamespace(model=model), choose=fail), "请把灯关上")
    assert not callbacks and purpose_collector.get() is None
