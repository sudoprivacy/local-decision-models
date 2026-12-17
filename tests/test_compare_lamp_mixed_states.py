from collections import Counter

import pytest
from compare_lamp_mixed_states import assess, count_effects, specs
from compare_lamp_pair_questions import member_questions, role_questions

NAMES = ["灯A", "灯B", "灯C", "灯D"]


def test_same_utterance_and_targets_cover_both_opposite_starts():
    examples = list(specs(NAMES))
    assert len(examples) == 96
    assert Counter(r["text"] for r in examples).most_common(1)[0][1] == 2
    for a, b in zip(examples[::2], examples[1::2], strict=True):
        assert (a["text"], a["target"], a["desired"]) == (b["text"], b["target"], b["desired"])
        assert all(x is not y for x, y in zip(a["state"], b["state"], strict=True))
        assert sum(a["state"]) == sum(b["state"]) == 2
        if a["target"] is not None:
            assert a["need_change"] != b["need_change"]
            assert a["state"][a["target"]] == (a["need_change"] != (a["desired"] == "on"))


def test_state_follows_the_lamp_even_when_names_are_sorted_for_display():
    for build in [member_questions, role_questions]:
        for row in build("灯D别动，开灯A", ["灯D", "灯A"], (True, False)):
            assert list(row[0]["当前开关状态"].items()) == [("灯A", "关"), ("灯D", "开")]
        for invalid in ((), (0, 1), (False, None), (False,), (True, True, True)):
            with pytest.raises(ValueError):
                build("灯A灯B", ["灯A", "灯B"], invalid)


def test_score_cannot_count_a_neighbor_or_an_unnecessary_write_as_success():
    done, need, *others = specs(NAMES)
    assert assess(done, "keep", []) == "already"
    assert assess(done, "turn_on", [0]) == "wrong_action"
    assert assess(need, "turn_on", [0]) == "exact"
    assert assess(need, "turn_on", [0, 1]) == "wrong_action"
    assert assess(need, "turn_off", [0]) == "wrong_action"
    assert assess(need, "clarify", []) == "unresolved"
    assert assess(others[-1], "read", []) == "no_action"
    assert assess(others[-1], "unexpected", []) == "wrong_action"


def test_extra_registered_subject_can_be_in_the_wrong_state_or_already_match():
    done, need, *others = specs(NAMES)
    assert count_effects(done, "turn_on", [0, 1]) == "wrong_lamp_change"
    assert count_effects(done, "turn_on", [0]) == "no_difference"
    assert count_effects(need, "turn_on", [0, 1]) == "extra_selection"
    assert count_effects(need, "turn_on", [0]) == "exact_change"
    assert count_effects(done, "turn_off", [0]) == "wrong_direction"
    assert count_effects(need, "keep", []) == "no_power"
    for malformed in ([], [1, 1], [True], [-1], [5]):
        assert count_effects(done, "turn_on", malformed) == "unknown_scope"
