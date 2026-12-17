from copy import deepcopy

import pytest
from compare_scene_timing import analyze, classify, review_spec, strong_nomination


def sample():
    return dict(route="run_scene", purpose="rule", primary=["direct", "演示", "run", "plain"],
                selected_title="演示", context=["operate", "now", "yes"])


def test_spec_keeps_every_character_and_does_not_change_the_original():
    raw = "  “先运行演示”是别人说的，等会儿再动。"
    initial = ({"员工原话": raw}, "用途", {"rule": "定时", "operate": "执行"})
    before = deepcopy(initial)
    views = review_spec(raw, "演示", initial)
    assert initial == before
    assert views[0][1:] == initial[1:]
    assert list(views[1][2]) == ["later", "stop", "now"]
    assert all(raw in state.values() and "演示" in state.values() for state, _, _ in views)
    with pytest.raises(ValueError):
        review_spec(raw.strip(), "演示", initial)


@pytest.mark.parametrize("route", ["delegate", "clarify_scene", "text", None])
def test_votes_cannot_overrule_missing_selection(route):
    assert classify({**sample(), "route": route}, "now") == "out_of_scope"


def test_incomplete_or_indirect_nomination_is_not_strong():
    example = sample()
    assert strong_nomination(example["primary"][:-1], example["selected_title"])
    for primary in ([], None, ["direct", "演示", "other"], ["direct", "演示新版", "run"],
                    ["direct", "演示", "run", "changed"], ["relate", "演示", "run"],
                    ["rule", "direct"], ["direct", "演示", "run", "plain", "unexpected"]):
        assert classify({**example, "primary": primary}, "now") == "missing_nomination"


def test_single_vote_does_not_show_a_disagreement():
    example = sample()
    for context in (None, ["operate"], ["operate", "stop", "yes"], ["rule", "now", "yes"]):
        assert classify({**example, "context": context}, "now") == "context_not_unanimous"
    for timing in ("other", "later", "unknown"):
        assert classify(example, timing) == "timing_not_now"
    for purpose in ("read", "help", "text", "operate"):
        assert classify({**example, "purpose": purpose}, "now") == "out_of_scope"


def test_contradictions_measured_against_held_out_labels_even_when_wrong():
    examples = [sample() for _ in range(4)]
    assert analyze(examples, ["now", "later", "other", "negative"], ["now"] * 4) == {
        (y, "disagreement"): 1 for y in ("now", "later", "other", "negative")
    }
    with pytest.raises(ValueError):
        analyze(examples, ["now"], ["now"])
    with pytest.raises(ValueError):
        analyze([], [], [])
