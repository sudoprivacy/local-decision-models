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
