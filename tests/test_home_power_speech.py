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


def test_direct_training_is_reproducible_and_disjoint_from_frozen_requests():
    import json
    from home_undo_direct_intent_training import build
    from home_undo_proposal_training import frozen_examples

    prior = [{"state": json.dumps({"员工原话": f"rehearsal {i}"})} for i in range(128)]
    held = {text for text, _ in cases() + frozen_examples()}
    rows, unique = build(prior, held)
    assert build(prior, held) == (rows, unique)
    assert len(rows) == 704
    assert all(json.loads(r["state"])["员工原话"] not in held for r in rows)
    assert all(len(q["options"]) == 5 and 0 <= q["gold"] < 5
               for r in rows for q in r.get("questions", []))


def test_reversed_choices_cannot_replace_a_different_action():
    plan = {"action": "review_restore", "target": "L", "target_power": False, "inference_ms": 10}
    calls = []

    def choose(state, question, choices):
        calls.append(tuple(choices))
        return ("review_restore" if len(calls) == 1 else "turn_off"), 6

    out = proposed_power_matches(plan, "撤回上一步", choose, verify_order=True)
    assert out == {"action": "clarify", "target": None, "inference_ms": 22}
    assert calls[0] == tuple(reversed(calls[1]))
    calls.clear()
    assert proposed_power_matches({**plan, "action": "turn_on"}, "开灯", choose, verify_order=True)["inference_ms"] == 16
    assert len(calls) == 1
