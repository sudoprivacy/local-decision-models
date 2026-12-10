import json
from unittest.mock import Mock

import pytest

import home_room_request_purpose as purpose


RAW = "  帮我理解并撤回上一笔。  "
ROOM = {"observed_at": "2026-12-10T07:00:00Z", "devices": [
    {"label": "灯1", "product_type": 3, "online": True, "state": {"power": True}}]}
COMPLETED = [{"label": "灯1", "before": False, "after": True}]


@pytest.mark.parametrize(("votes", "result"), [
    (["undo_latest"], {"target": "灯1", "target_power": False, "action": "review_restore"}),
    (["undo_named", 0], {"target": "灯1", "target_power": False, "action": "review_restore"}),
    (["help", "recovery"], {"target": None, "action": "help_request", "topic": "recovery"}),
    (["text"], {"target": None, "action": "text_request"}),
    (["hold"], {"target": None, "action": "hold"}),
    (["rule"], {"target": None, "action": "future_rule"}),
])
def test_output_follows_model_vote_and_preserves_employee_words(votes, result):
    choose = Mock(side_effect=[(v, 7) for v in votes])
    output = purpose.select_purpose_action(RAW, ROOM, COMPLETED, "灯1", choose)
    assert output == {**result, "inference_ms": 7 * len(votes)}
    for call in choose.call_args_list:
        assert RAW in call.args[0].values()


def test_latest_undo_requires_a_receipt_and_matching_state():
    choose = Mock(return_value=("undo_latest", 4))
    assert purpose.select_purpose_action(RAW, ROOM, [], None, choose)["action"] == "clarify"
    changed = {"label": "灯1", "before": True, "after": False}
    assert purpose.select_purpose_action(RAW, ROOM, [changed], "灯1", choose)["action"] == "unavailable"


def test_query_purpose_rejects_a_conflicting_write_suggestion(monkeypatch):
    choose = Mock(return_value=("read", 7))
    selector = Mock(return_value={"target": "灯1", "action": "turn_off", "inference_ms": 11})
    monkeypatch.setattr(purpose, "select_room_action", selector)
    assert purpose.select_purpose_action(RAW, ROOM, [], None, choose) == {
        "target": None, "action": "clarify", "inference_ms": 18}
    selector.assert_called_once_with(RAW, ROOM, choose, include_inventory=True, include_groups=True, ground_kelvin=False, choose_pair=None, panel_purpose=None, prefetched_group=None)


def test_operate_skips_inventory_scoring_and_keeps_group_selection(monkeypatch):
    selector = Mock(return_value={"target": "灯1", "action": "turn_on", "inference_ms": 8})
    monkeypatch.setattr(purpose, "select_room_action", selector)
    choose = Mock(return_value=("operate", 6))
    result = purpose.select_purpose_action(RAW, ROOM, [], None, choose, ground_kelvin=True)
    assert result["inference_ms"] == 14
    selector.assert_called_once_with(RAW, ROOM, choose, include_inventory=False, include_groups=True, ground_kelvin=True, choose_pair=None, panel_purpose=None, prefetched_group=None)


def test_training_is_reproducible_and_rejects_holdout_overlap(tmp_path):
    from home_request_purpose_training import prepare

    rows = (json.dumps({"state": json.dumps({"员工原话": f"rehearsal-{i}"})}) for i in range(80))
    (tmp_path / "parent-train.jsonl").write_text("\n".join(rows), encoding="utf-8")
    held = tmp_path / "held-texts.json"
    held.write_text("[]", encoding="utf-8")
    prepare(tmp_path)
    training = tmp_path / "data/train.jsonl"
    payload = training.read_bytes()
    assert len(payload.splitlines()) == 512
    prepare(tmp_path)
    assert training.read_bytes() == payload
    held.write_text(json.dumps(["rehearsal-12"]), encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps"):
        prepare(tmp_path)
    assert training.read_bytes() == payload

def test_batched_routing_uses_identical_prompts_and_never_consumes_a_passive_scope():
    room = {**ROOM, "devices": ROOM["devices"] + [{**ROOM["devices"][0], "label": "灯2"}]}
    def votes():
        yield "hold"
        raise AssertionError("unneeded scope verdict consumed")
    pair = Mock(return_value=(votes(), 11))
    choose = Mock(side_effect=AssertionError("unexpected single vote"))
    answer = purpose.select_purpose_action(RAW, room, [], None, choose, ground_panel=True, route_pair=pair)
    assert answer["action"] == "hold" and answer["inference_ms"] == 11
    pair.assert_called_once_with(purpose.purpose_question(RAW), purpose.group_scope_question(RAW, True))


def test_batched_routing_skips_the_duplicate_scope_vote_and_counts_gpu_time_once():
    room = {**ROOM, "devices": ROOM["devices"] + [{**ROOM["devices"][0], "label": "灯2"}]}
    pair = Mock(return_value=(iter(["read", False]), 9))
    from home_room_selection import ROOM_INVENTORY
    choose = Mock(return_value=(ROOM_INVENTORY, 3))
    answer = purpose.select_purpose_action(RAW, room, [], None, choose, route_pair=pair)
    assert answer == {"target": "room", "action": "list_devices", "inference_ms": 12}
    assert choose.call_count == 1
