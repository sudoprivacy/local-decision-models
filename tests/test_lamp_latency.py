import sys
from collections import Counter
from types import SimpleNamespace

import pytest
from home_decision_provider import Scorer, TiedDecision
from home_lamp_latency_cases import ROOMS, lamp_trials, matched


def test_holdout_changes_question_and_target_together():
    rows = [r for names in ROOMS for r in lamp_trials(names)]
    assert len(set(r[1] for r in rows)) == len(rows) == 88
    assert Counter(r[0] for r in rows) == dict(power=32, brightness=16, read=8, hold=32)
    for names in ROOMS:
        for _, text, _, i, _ in lamp_trials(names):
            assert names[i] in text
    with pytest.raises(ValueError):
        list(lamp_trials(("甲", "甲", "乙", "丙")))
    assert not matched(dict(target="other", action="turn_on"), "power", "named", False, None)
    assert not matched(dict(target="named", action="turn_off"), "hold", "named", True, None)
    assert not matched(dict(target="named", action="dim", room_brightness=dict(goal=85)), "brightness",
                       "named", True, 85)


@pytest.mark.parametrize("before,probs,repeat", [
    (False, [.96, .03, .01], False),
    (True, [.05, .95, 0], False),
    (True, [.01, .94, .05], True),
    (True, [.16, .16, .68], True),
    (True, [.97, .03, 0], True),
    (False, [.50, .50, 0], True),
    (None, [.01, .04, .95], False),
])
def test_cache_review_never_changes_the_question_or_silently_drops_retry_cost(monkeypatch, before, probs, repeat):
    scorer = object.__new__(Scorer)
    template = SimpleNamespace(truncation_strategy="old")
    scorer.engine = SimpleNamespace(template=template)
    state = {"设备": {"灯甲": {"在线": True, "power": before}}, "选中的设备": "灯甲"}
    question = {"question": "test", "options": ["开", "关", "其他"]}
    pair = SimpleNamespace(reused=0, review_power=None)
    calls = []

    def score(engine, s, q):
        assert s is state and q is question and engine is scorer.engine
        assert template.truncation_strategy == "raise"
        calls.append(1)
        if len(calls) == 1:
            assert pair.review_power is before
            if before is not None:
                pair.reused = 832
            return dict(probabilities=probs, latency_ms=120)
        return dict(probabilities=[.97, .02, .01], latency_ms=425)

    monkeypatch.setitem(sys.modules, "home_target_score", SimpleNamespace(score_options=score))
    actions = ["turn_on", "turn_off", "unsupported"]
    choice, ms = scorer.choose(state, question, actions, require_full_input=True, lamp_pair=pair)
    assert choice == ("turn_on" if repeat else actions[probs.index(max(probs))])
    assert ms == (545 if repeat else 120) and len(calls) == 1 + repeat
    assert template.truncation_strategy == "old"


def test_tied_full_retry_still_abstains(monkeypatch):
    scorer = object.__new__(Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="old"))
    pair = SimpleNamespace(reused=0, review_power=None)
    source = iter([dict(probabilities=[.2, .8], latency_ms=120), dict(probabilities=[.5, .5], latency_ms=450)])

    def ambiguous(*args):
        pair.reused = 832
        return next(source)

    monkeypatch.setitem(sys.modules, "home_target_score", SimpleNamespace(score_options=ambiguous))
    state = {"设备": {"a": {"在线": True, "power": False}}, "选中的设备": "a"}
    with pytest.raises(TiedDecision) as error:
        scorer.choose(state, {}, ["turn_on", "turn_off"], require_full_input=True, lamp_pair=pair)
    assert error.value.elapsed_ms == 570
    assert scorer.engine.template.truncation_strategy == "old"
