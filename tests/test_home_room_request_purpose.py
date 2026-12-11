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


@pytest.mark.parametrize(("vote", "proposal", "expected", "elapsed"), [
    (False, None, "hold", 5),
    (True, ("room", "list_devices"), "list_devices", 12),
    (True, ("灯1", "turn_on"), "hold", 12),
    (True, ("灯1", "list_devices"), "hold", 12),
])
def test_inventory_review_requires_both_votes_and_cannot_escalate_a_hold(
        monkeypatch, vote, proposal, expected, elapsed):
    intent = Mock(side_effect=[("hold", 2), (vote, 3)])
    operational = Mock()
    select = Mock(return_value={"target": proposal[0], "action": proposal[1], "inference_ms": 7}
                  if proposal else None)
    monkeypatch.setattr(purpose, "select_room_action", select)
    result = purpose.select_purpose_action(RAW, ROOM, COMPLETED, "灯1", operational,
                                          choose_purpose=intent, review_inventory=True)
    assert (result["action"], result["inference_ms"]) == (expected, elapsed)
    assert all(call.args[0]["员工原话"] == RAW for call in intent.call_args_list)
    if vote:
        select.assert_called_once_with(RAW, ROOM, operational, include_inventory=True, include_groups=True)
    else:
        select.assert_not_called()


def test_separate_purpose_adapter_handles_receipts_without_operational_votes():
    operational = Mock(side_effect=AssertionError("unexpected operational question"))
    intent = Mock(side_effect=[("undo_named", 6), (0, 4)])
    result = purpose.select_purpose_action(RAW, ROOM, COMPLETED, "灯1", operational, choose_purpose=intent)
    assert (result["action"], result["target_power"], result["inference_ms"]) == ("review_restore", False, 10)
    assert all(RAW in call.args[0].values() for call in intent.call_args_list)


def test_operational_questions_use_the_operational_adapter(monkeypatch):
    operational = Mock()
    intent = Mock(return_value=("operate", 2))
    selector = Mock(return_value={"target": "灯1", "action": "turn_off", "inference_ms": 11})
    monkeypatch.setattr(purpose, "select_room_action", selector)
    result = purpose.select_purpose_action(RAW, ROOM, COMPLETED, "灯1", operational, choose_purpose=intent)
    assert result["inference_ms"] == 13
    assert selector.call_args.args == (RAW, ROOM, operational)
    intent.assert_called_once_with(*purpose.purpose_question(RAW))


def test_query_purpose_rejects_a_conflicting_write_suggestion(monkeypatch):
    choose = Mock(return_value=("read", 7))
    selector = Mock(return_value={"target": "灯1", "action": "turn_off", "inference_ms": 11})
    monkeypatch.setattr(purpose, "select_room_action", selector)
    assert purpose.select_purpose_action(RAW, ROOM, [], None, choose, member_batch=Mock()) == {
        "target": None, "action": "clarify", "inference_ms": 18}
    selector.assert_called_once_with(RAW, ROOM, choose, include_inventory=True, include_groups=True,
                                    ground_kelvin=False, choose_pair=None, panel_purpose=None,
                                    lamp_members=False, member_batch=None, use_member_direction=False, legacy_compound=True)


def test_operate_skips_inventory_scoring_and_keeps_group_selection(monkeypatch):
    selector = Mock(return_value={"target": "灯1", "action": "turn_on", "inference_ms": 8})
    monkeypatch.setattr(purpose, "select_room_action", selector)
    choose = Mock(return_value=("operate", 6))
    member_batch = Mock()
    result = purpose.select_purpose_action(RAW, ROOM, [], None, choose, ground_kelvin=True, member_batch=member_batch)
    assert result["inference_ms"] == 14
    selector.assert_called_once_with(RAW, ROOM, choose, include_inventory=False, include_groups=True,
                                    ground_kelvin=True, choose_pair=None, panel_purpose=None,
                                    lamp_members=False, member_batch=member_batch, use_member_direction=False, legacy_compound=True)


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


def test_compact_reads_keep_actor_text_device_state_and_panel_channel():
    from home_room_request_purpose import select_read_action
    text = "  想知道面板的第二路现在是什么状态。  "
    room = {"observed_at": "2026-12-11T00:00:00Z", "devices": [
        {"label": "面板", "product_type": 13, "online": True, "state": {"channel_power": {"2": True}}},
        {"label": "灯", "product_type": 3, "online": True, "state": {"power": False}},
    ]}
    votes = iter(["面板", "2"])
    def choose(state, prompt, options):
        assert state.get("员工原话", state.get("用户原话")) == text
        if "设备" in state and isinstance(state["设备"], dict):
            assert state["设备"]["灯"]["power"] is False and ("room", "list_devices") in options
        vote = next(votes)
        assert vote in options
        return vote, 5
    out = select_read_action(text, room, choose)
    assert out["target"] == "面板" and out["action"] == "read" and out["channel"] == 2
    assert out["inference_ms"] == 10 and out["panel_part"] == "channel"


def test_largest_registered_room_read_fits_the_scoring_head():
    from home_room_request_purpose import select_read_action
    room = {"observed_at": "2026-12-11T00:00:00Z", "devices": [
        {"label": f"灯{i}", "product_type": 3, "online": False, "state": {"power": False}} for i in range(13)
    ]}
    def choose(state, prompt, options):
        assert len(options) == 15
        return ("room", "list_devices"), 9
    assert select_read_action("这个房间里有哪些设备？", room, choose) == {
        "target": "room", "action": "list_devices", "inference_ms": 9}
