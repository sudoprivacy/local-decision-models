"""The comparison may use preservation scope, never the proposed on/off direction."""

from copy import deepcopy
from pathlib import Path

import pytest
from test_home_base_direction_specialist import confident
from test_home_base_release_audit import trio


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_direction_consensus

    return home_base_direction_consensus


def _reviews(api, keep, op):
    power = api.direction.effects.power

    def confident_pair(value):
        roles = [value, value]
        roles[keep] = "preserve"
        return confident(api.direction, power.PAIRS.index(tuple(roles)))

    new = confident_pair(op)
    old = confident_pair("off" if op == "on" else "on")
    weak = tuple(
        tuple(0.8 * x + 0.2 * y for x, y in zip(a, b, strict=True)) for a, b in zip(new, old, strict=True)
    )
    assert api.direction.effects.decide(weak) == power.OTHER
    return old, weak, new


@pytest.mark.parametrize("keep", [0, 1])
@pytest.mark.parametrize("op", ["on", "off"])
def test_same_choice_in_both_primary_directions_requires_explicit_hold(api, keep, op):
    record = trio(api.audit)[0][0]["record"]
    room = api.audit.coverage._input(record)
    text = record["text"]
    reviews = _reviews(api, keep, op)

    def score(*choices):
        batch = api.audit.final_state_questions(room, text)
        probs = [[float(c == k) for c in q["codes"]] for q, k in zip(batch, choices, strict=True)]
        return api.audit.score_batch(batch, lambda _: (probs, 11), turn_review=True)

    def select(trace, changed=False):
        return api.use_contrast(room, text, trace, *reviews, scope_changed=changed)

    for primary in ("on", "off"):
        names = [primary, primary]
        names[keep] = "preserve"
        trace = score("one", *names, "named_now")
        original = deepcopy(trace)
        assert select(trace) and not select(trace, True)
        assert original == trace
        assert not select(score("one", *reversed(names), "named_now"))
        assert not select(score("one", *names, "hold"))
        names[keep] = "stop"
        assert not select(score("one", *names, "named_now"))
        trace["h"] = "0" * 64
        with pytest.raises(ValueError, match="mismatched_score"):
            select(trace)
    assert not select(score("pair", "on", "off", "named_now"))
    with pytest.raises(ValueError, match="scope_flag"):
        select(None, 1)
    for other in ("打开青灯", "青灯打开，青灯关掉", "青灯亮度30%，灰灯不动"):
        assert not api.use_contrast(room, other, None, *reviews, scope_changed=False)


def test_uncertain_or_changed_target_never_counts_as_agreement(api):
    old, weak, new = _reviews(api, 1, "off")
    _, _, other = _reviews(api, 0, "off")
    assert api._consensus(old, weak, new)
    assert not api._consensus(old, weak, other)
    assert not api._consensus(old, new, new)
    assert not api._consensus(old, weak, weak)
    for i in range(3):
        wrong = list(weak)
        wrong[i] = old[i] if i < 2 else other[i]
        assert not api._consensus(old, tuple(wrong), new)
        wrong[i] = tuple(1 / len(wrong[i]) for _ in wrong[i])
        assert not api._consensus(old, tuple(wrong), new)
    with pytest.raises(ValueError, match="invalid_effects_scores"):
        api._consensus(old, weak, (new[0], new[1], (float("nan"), 0, 0, 0)))
