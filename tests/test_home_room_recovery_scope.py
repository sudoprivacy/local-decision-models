from unittest.mock import Mock

from home_recovery_review import state_source_proposal
from home_room_selection import ROOM_INVENTORY, select_room_action


def room():
    devices = [{"label": "A", "product_type": 3, "online": True, "state": {"power": True}},
               {"label": "B", "product_type": 3, "online": True, "state": {"power": False}}]
    return {"observed_at": "2026-12-10T00:00:00+00:00", "devices": devices}


def test_same_words_follow_the_last_completed_operation():
    text = "撤销上一步"
    changes = [{"label": "A", "before": False, "after": True},
               {"label": "B", "before": True, "after": False}]
    for latest, expected in (("A", False), ("B", True), (None, None)):
        choose = Mock(side_effect=[("restore", 3), ("previous", 7), ("previous", 9)])
        answer = select_room_action(text, room(), choose, include_groups=True,
                                    completed_power_changes=changes, latest_change=latest)
        assert (answer["target"], answer.get("target_power"), answer["inference_ms"]) == (latest, expected, 19)
        assert choose.call_args_list[0].args[0]["用户原话"] == text
        assert all(call.args[0]["员工原话"] == text for call in choose.call_args_list[1:])


def test_literal_recovery_and_no_receipt_still_call_model():
    choose = Mock(side_effect=[("restore", 2), (0, 5), (0, 6)])
    answer = select_room_action("恢复办公室演示灯", room(), choose, completed_power_changes=[])
    assert (answer["action"], answer["target"], choose.call_count) == ("clarify", None, 3)


def test_ordinary_inventory_and_deferred_requests_use_the_same_first_question():
    query = Mock(side_effect=[("ordinary", 3), (ROOM_INVENTORY, 5)])
    hold = Mock(return_value=("hold", 7))
    result = select_room_action("办公室里有什么？", room(), query, include_groups=True, completed_power_changes=[])
    assert result == {"target": "room", "action": "list_devices", "inference_ms": 8}
    result = select_room_action("明天再撤销", room(), hold, include_groups=True, completed_power_changes=[])
    assert result == {"target": None, "action": "clarify", "inference_ms": 7}
    assert query.call_args_list[0].args[1:] == hold.call_args.args[1:]
    assert hold.call_count == 1


def test_state_source_probe_uses_history_only_when_model_selects_it():
    text = "把灯变回刚才的样子"
    events = [{"label": "A", "before": False, "after": True}]
    historical = Mock(side_effect=[("history", 3), ("now", 2), ("previous", 5), ("previous", 7)])
    reply = state_source_proposal(text, room(), events, "A", historical)
    assert reply == {"action": "review_restore", "target": "A", "target_power": False, "inference_ms": 17}
    assert historical.call_args_list[0].args[0] == {"用户原话": text}
    hold = Mock(side_effect=[("history", 2), ("later", 3)])
    assert state_source_proposal(text, room(), events, "A", hold)["action"] == "clarify"
    assert hold.call_count == 2


def test_state_source_probe_preserves_normal_room_selection():
    text = "办公室里有什么？"
    choose = Mock(side_effect=[("explicit", 3), (False, 5), (ROOM_INVENTORY, 7)])
    reply = state_source_proposal(text, room(), [], None, choose)
    assert reply == {"target": "room", "action": "list_devices", "inference_ms": 15}
    assert all(call.args[0]["用户原话"] == text for call in choose.call_args_list)
