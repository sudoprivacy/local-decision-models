"""Check the class vote at each group entry point without dispatching commands."""

from unittest.mock import Mock

import pytest
from home_room_request_purpose import select_purpose_action
from home_room_selection import (
    group_device_class_question,
    lamp_direction_question,
    mixed_group_class_question,
    select_power_group,
    verify_single_lamp_scope,
)

RAW = "  演播间的吊灯和两组控制器都需要处理。  "
ROOM = {"observed_at": "2026-11-01T00:00:00Z", "devices": [
    {"label": name, "product_type": 3, "online": True, "state": {"power": False}}
    for name in ("吊灯甲", "吊灯乙")
]}


def unexpected(*args, **kwargs):
    pytest.fail("a mixed request must not continue to one category or consume a direction")


@pytest.mark.parametrize("mode", ["serial", "scope_pair", "direction_pair"])
@pytest.mark.parametrize("enabled", [False, True])
def test_class_vote_does_not_create_a_partial_group(mode, enabled):
    # No controls of the second kind in this inventory. The class vote concerns
    # the complete request, even when the requested scope is unavailable.
    expected = (mixed_group_class_question if enabled else group_device_class_question)(RAW)
    assert expected[0] == {"员工原话": RAW}
    assert ("mixed" in expected[2]) is enabled
    vote = "mixed" if enabled else "other"
    calls = []

    def choose(state, question, options):
        calls.append("score")
        if True in options:
            assert state == {"用户原话": RAW}
            return True, 11
        assert (state, question, options) == expected
        return vote, 13

    def scope_pair(first, second):
        calls.append("both")
        assert first[0] == {"用户原话": RAW} and second == expected
        return [True, vote], 17

    def direction_pair(first, second):
        calls.append("direction")
        assert first == expected and second == lamp_direction_question(RAW)

        def votes():
            yield vote
            unexpected()

        return votes(), 19

    result = select_purpose_action(
        RAW, ROOM, [], None, choose, choose_purpose=Mock(return_value=("operate", 5)),
        group_pair=scope_pair if mode == "scope_pair" else None, ground_panel=True,
        direction_pair=direction_pair if mode == "direction_pair" else None,
        member_batch=unexpected, use_member_direction=True, mixed_group_class=enabled,
    )
    stages, cost = {"scope_pair": (["both"], 17), "direction_pair": (["score", "direction"], 30),
                    "serial": (["score", "score"], 24)}[mode]
    assert calls == stages
    assert result == {"target": "clarify", "action": "clarify", "inference_ms": 5 + cost}


def test_member_review_does_not_expand_a_mixed_request_to_only_lights():
    def members(raw, names):
        assert raw == RAW and names == ["吊灯甲", "吊灯乙"]
        return ["turn_on", "turn_on"], 7

    def choose(*spec):
        assert spec == mixed_group_class_question(RAW)
        return "mixed", 3

    result = verify_single_lamp_scope(
        RAW, ROOM, choose, members, "吊灯甲", "turn_on", 5, class_question=mixed_group_class_question,
    )
    assert result == {"target": "clarify", "action": "clarify", "inference_ms": 15}


@pytest.mark.parametrize("review", ["exact", "different"])
def test_homogeneous_selection_still_needs_exact_inventory_review(review):
    text = "请打开所有吊灯"

    def choose(state, question, options):
        if "mixed" in options:
            assert (state, question, options) == mixed_group_class_question(text)
            return "lamp", 2
        if "全部灯具" in options:
            return "全部灯具", 3
        if "exact" in options:
            assert state["将被操作的全部设备"] == ["吊灯甲", "吊灯乙"]
            return review, 5
        assert review == "exact" and "turn_on" in options
        return "turn_on", 7

    result = select_power_group(text, ROOM, choose, class_question=mixed_group_class_question)
    if review == "exact":
        assert result["members"] == ["吊灯甲", "吊灯乙"]
        assert result["action"] == "turn_on" and result["inference_ms"] == 17
    else:
        assert result == {"target": "clarify", "action": "clarify", "inference_ms": 10}


@pytest.mark.parametrize("enabled", [False, True])
def test_employee_history_uses_only_the_enabled_class_prompt(enabled):
    import json
    from types import SimpleNamespace

    import home_decision_provider as provider

    history = dict(ROOM, completed_power_changes=[], latest_change=None)
    observation = provider.read_observation([
        {"role": "system", "content": provider.ROOM_HISTORY_PREFIX + json.dumps(history)},
        {"role": "user", "content": RAW},
    ])
    scorer = object.__new__(provider.Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, ground_room_panel=True, mixed_group_class=enabled)
    votes = iter(["operate", True, "mixed" if enabled else "other"])
    calls = []

    def score(state, prompt, keys, *, require_full_input, **roles):
        assert require_full_input and RAW in state.values()
        vote = next(votes)
        assert vote in keys
        calls.append((state, prompt, keys))
        return vote, 11

    scorer.choose = score
    reply = scorer.observed_room(RAW, observation)
    assert len(calls) == 3
    state, question, options = (mixed_group_class_question if enabled else group_device_class_question)(RAW)
    assert calls[-1] == (state, {"question": question, "options": list(options.values())}, list(options))
    assert reply["executed"] is False and reply["action"] == "clarify"
    assert reply["inference_ms"] == 33 and not reply.get("members")
