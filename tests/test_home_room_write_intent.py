from unittest.mock import Mock

import pytest

from home_room_write_intent import ADJUSTMENTS, check_adjustment_request
from home_room_write_intent_cases import examples
from home_room_adjustment_training import held_examples, prepare


@pytest.mark.parametrize("action", sorted(ADJUSTMENTS))
def test_adjustment_requires_act_vote_and_preserves_the_grounded_target(action):
    plan = {"target": "bound-device", "action": action, "inference_ms": 40}
    raw = "  这是员工的原话  "
    for vote, result in (("act", action), ("hold", "hold"), ("explain", "explain"), (None, "clarify")):
        choose = Mock(return_value=(vote, 7))
        answer = check_adjustment_request(plan, raw, choose)
        state, _, options = choose.call_args.args
        assert state == {"员工原话": raw}
        assert set(options) == {"act", "explain", "hold"}
        assert answer["action"] == result and answer["inference_ms"] == 47
        assert answer["target"] == ("bound-device" if vote is not None else None)
        assert answer.get("about_action") == (action if vote == "explain" else None)


def test_reads_are_not_rescored_and_inconsistent_votes_never_authorize_movement():
    read = {"action": "read", "target": "curtain", "inference_ms": 40}
    assert check_adjustment_request(read, "位置？", None) is read
    choose = Mock(side_effect=[("act", 5), ("hold", 6)])
    result = check_adjustment_request({**read, "action": "position"}, "原话", choose, verify_order=True)
    assert result["action"] not in ADJUSTMENTS and result["inference_ms"] == 51
    forward, reverse = choose.call_args_list
    assert tuple(forward.args[2]) == tuple(reversed(reverse.args[2]))


@pytest.mark.parametrize("raw,response", [("请解释如何把窗帘开到100%", "speech"),
                                        ("明天再开到一半", "defer"), ("再开百分之十", "other")])
def test_direction_word_does_not_turn_any_percentage_into_a_device_goal(raw, response):
    from home_room_write_intent import ground_curtain_position
    room = {"devices": [dict(product_type=6, label="motor", online=True, state=dict(
        travel_calibrated=True, position_percent=20, target_position_percent=20))]}
    action = dict(target="motor", action="open", inference_ms=4)
    choose = Mock(return_value=(response, 2))
    result = ground_curtain_position(action, raw, room, choose)
    assert result == {**action, "action": "clarify", "inference_ms": 6}
    choose.assert_called_once()
    assert ground_curtain_position(action, "开一下帘子", room, Mock(side_effect=AssertionError)) == action


def test_synthetic_training_keeps_frozen_language_out(tmp_path):
    import json

    parent = [{"state": json.dumps({"员工原话": f"synthetic rehearsal {i}"})} for i in range(48)]
    (tmp_path / "parent-train.jsonl").write_text("\n".join(map(json.dumps, parent)), encoding="utf-8")
    (tmp_path / "held-texts.json").write_text(json.dumps([x[1] for x in examples()]), encoding="utf-8")
    prepare(tmp_path)
    dataset = tmp_path / "data/train.jsonl"
    frozen = dataset.read_bytes()
    rows = [json.loads(line) for line in frozen.splitlines()]
    assert len(rows) == 192
    assert len({x[1] for x in held_examples()}) == 12
    texts = {json.loads(r["state"])["员工原话"] for r in rows}
    assert texts.isdisjoint([x[1] for x in (*examples(), *held_examples())])
    prepare(tmp_path)
    assert dataset.read_bytes() == frozen


@pytest.mark.parametrize("raw,choice,goal", [
    ("前值２０％，请调到二十分之一。", 1, 5),
    ("六成半。", 0, 65),
    ("百分之十点五", 0, None),
    ("超过 120%。", 0, None),
    ("怎么把帘子移到5%？", "speech", None),
    ("不必移动到一半。", "defer", None),
])
def test_model_selects_an_exact_original_quantity(raw, choice, goal):
    from home_room_curtain_position import extract_curtain_request
    def select(state, prompt, choices):
        assert state["user_request"] == raw and choice in choices
        return choice, 13
    value, cost = extract_curtain_request(select, raw)
    assert cost == 13
    effective = int(value) if value is not None and value.denominator == 1 and 0 <= value <= 100 else None
    assert effective == goal


def test_curtain_slot_refuses_an_overfilled_decision_head():
    from home_room_curtain_position import extract_curtain_request
    choose = Mock(side_effect=AssertionError)
    assert extract_curtain_request(choose, " ".join(f"{i}%" for i in range(14))) == (None, 0)


@pytest.mark.parametrize("online,calibrated,position,target", [
    (False, True, 10, 10), (True, False, 10, 10), (True, True, 7, 10),
    (True, True, False, 0), (True, True, 1, True),
])
def test_uncertain_motor_state_never_acquires_a_grounded_move(online, calibrated, position, target):
    from home_room_write_intent import ground_curtain_position
    row = dict(product_type=6, label="motor", online=online, state=dict(travel_calibrated=calibrated,
               position_percent=position, target_position_percent=target))
    plan = dict(target="motor", action="position", inference_ms=7)
    result = ground_curtain_position(plan, "移动到5%", {"devices": [row]}, Mock(side_effect=AssertionError))
    assert result == {**plan, "action": "unavailable"}


@pytest.mark.parametrize("votes,action", [
    (["move", "move"], "position"), (["move", "text"], "clarify"),
    (["text"], "explain"), (["wait"], "hold"),
])
def test_curtain_execution_requires_consistent_reading_of_original_request(votes, action):
    from home_room_curtain_position import confirm_curtain_move

    raw = "  帮我润色：把窗帘开到五成。  "
    choose = Mock(side_effect=[(vote, 7) for vote in votes])
    assert confirm_curtain_move(raw, 50, choose) == (action, 7 * len(votes))
    calls = choose.call_args_list
    assert all(call.args[0]["员工原话"] == raw for call in calls)
    if len(votes) == 2:
        assert tuple(calls[0].args[2]) == tuple(reversed(calls[1].args[2]))

    def pair(first, second):
        assert first[:2] == second[:2]
        assert list(first[2].items()) == list(reversed(second[2].items()))
        assert first == calls[0].args
        if len(votes) == 2:
            assert second == calls[1].args
        return iter(votes), 9  # An unused reversed vote must never be consumed.
    assert confirm_curtain_move(raw, 50, Mock(side_effect=AssertionError), choose_pair=pair) == (action, 9)


def test_curtain_training_uses_runtime_questions_and_refuses_held_rehearsal(tmp_path):
    import json
    from home_curtain_delivery_training import prepare
    from home_room_curtain_position import curtain_delivery_question

    prior = [{"state": json.dumps({"员工原话": f"rehearsal {i}"}), "questions": []} for i in range(48)]
    (tmp_path / "parent-train.jsonl").write_text("\n".join(map(json.dumps, prior)), encoding="utf-8")
    held = tmp_path / "held-texts.json"
    held.write_text("[]", encoding="utf-8")
    prepare(tmp_path)
    payload = (tmp_path / "data/train.jsonl").read_bytes()
    rows = [json.loads(line) for line in payload.splitlines()]
    prompt = curtain_delivery_question("任意原话", 30)[1]
    delivery = [r for r in rows if r["questions"] and r["questions"][0]["question"] == prompt]
    assert len(rows) == 192 and len(delivery) == 96
    assert len({json.loads(r["state"])["员工原话"] for r in delivery}) == 96
    held.write_text(json.dumps(["rehearsal 0"]), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        prepare(tmp_path)
    assert (tmp_path / "data/train.jsonl").read_bytes() == payload
