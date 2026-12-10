from home_power_speech import proposed_power_matches
from home_undo_speech_pairs import cases


def test_independent_decision_sees_raw_and_can_only_keep_the_original_write():
    request = "上一笔点灯要怎么撤回"
    plan = {"action": "review_restore", "target": "L2", "target_power": False, "inference_ms": 93}

    def vote(kind):
        def choose(state, question, options):
            assert state == {"员工原话": request}
            assert kind is None or kind in options
            return kind, 8
        return choose

    assert proposed_power_matches(plan, request, vote("review_restore")) == {**plan, "inference_ms": 101}
    for kind in ("turn_off", "turn_on", "hold", "question", None):
        got = proposed_power_matches(plan, request, vote(kind))
        assert got == {"action": "question" if kind == "question" else "clarify", "target": None, "inference_ms": 101}
    unavailable = {"action": "unavailable", "target": None, "inference_ms": 92}
    assert proposed_power_matches(unavailable, request, None) is unavailable


def test_pairs_hold_out_whole_new_utterances():
    new = cases()
    assert len(new) == len({text for text, _ in new}) == 32
    assert all(new[index][1] != new[index + 1][1] for index in range(0, len(new), 2))
