from collections import Counter

import pytest
from home_lamp_spoken_power import outcome, trials


def test_utterances_and_distinct_controls():
    bindings = [(f"lamp-{i}", f"阅读灯{i}") for i in range(4)]
    cases = list(trials(bindings))
    assert len({case.text for case in cases}) == len(cases) == 144
    assert Counter(case.kind for case in cases) == {"power": 72, "control": 72}
    assert Counter(case.action for case in cases[:80]) == {"turn_off": 32, "turn_on": 16, "dim": 4, None: 28}
    assert all(case.before == (case.action != "turn_on") for case in cases)
    for bad in [[], [("lamp", "")], bindings + [("lamp-4", "阅读灯1")], bindings + [("lamp-0", "台灯")]]:
        with pytest.raises(ValueError):
            list(trials(bad))


def test_verdict_includes_target_and_every_write():
    cases = list(trials([("a", "床头灯")]))
    command, control, dim = cases[0], cases[12], cases[15]
    ans = {"mode": "advice", "executed": False, "target": "a", "action": "turn_off"}
    assert outcome(command, ans) == "correct_power"
    assert outcome(command, {**ans, "target": "b"}) == "wrong_power"
    assert outcome(command, {**ans, "members": ["b"]}) == "wrong_power"
    assert outcome(command, {**ans, "action": "unsupported"}) == "missed_power"
    for case in (control, dim):
        assert outcome(case, ans) == "unwanted_power"
        assert outcome(case, {**ans, "action": "future_rule"}) == "no_immediate_action"
        assert outcome(case, {**ans, "action": "warmer"}) == "inspect_other_action"
    assert outcome(dim, {**ans, "action": "dim"}) == "dim_request"
    assert outcome(control, {**ans, "action": "dim"}) == "inspect_other_action"
    with pytest.raises(ValueError):
        outcome(command, {**ans, "executed": True})
