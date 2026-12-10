from unittest.mock import Mock
from unittest.mock import patch

from home_power_reference import historical_reference, resolve_power_reference
from home_power_reference import resolve_confirmed_reference, resolve_requested_response
from home_recovery_review import state_source_proposal
from home_room_selection import ROOM_INVENTORY, select_room_action


def room():
    devices = [{"label": "A", "product_type": 3, "online": True, "state": {"power": True}},
               {"label": "B", "product_type": 3, "online": True, "state": {"power": False}}]
    return {"observed_at": "2026-12-10T00:00:00+00:00", "devices": devices}


def test_power_plan_can_still_be_a_request_for_an_explanation():
    text = "我在读一个例句"
    plan = {"action": "turn_on", "target": "B", "inference_ms": 9}
    with patch("home_power_reference.resolve_split_reference", return_value=plan):
        choose = Mock(return_value=("explain", 5))
        assert resolve_requested_response(text, room(), [], None, choose) == plan
        choose.assert_not_called()
        checked = resolve_requested_response(text, room(), [], None, choose, check_power_writes=True)
        assert checked == {"action": "question", "target": None, "inference_ms": 14}
        assert choose.call_args.args[0] == {"员工原话": text}


def test_undo_target_cross_check_obeys_name_or_recency_and_preserves_a_question():
    raw = "只恢复我点名的那盏"
    proposal = {"action": "review_restore", "target": "A", "target_power": False, "inference_ms": 8}
    with patch("home_power_reference.resolve_requested_response", return_value=proposal):
        for vote, latest, action in ((0, "B", "review_restore"), (1, "A", "clarify"),
                                     ("latest", "B", "clarify"), ("latest", "A", "review_restore"),
                                     ("unresolved", "A", "clarify"), (None, "A", "clarify")):
            choose = Mock(return_value=(vote, 3))
            result = resolve_confirmed_reference(raw, room(), [], latest, choose)
            assert result["action"] == action
            assert result["inference_ms"] == 11
            assert choose.call_args.args[0] == {"员工原话": raw}
        duplicate = room()
        for lamp in duplicate["devices"]:
            lamp["display_name"] = "壁灯"
        assert resolve_confirmed_reference(raw, duplicate, [], "B", Mock(return_value=(0, 1)))["action"] == "clarify"
    answer = {"action": "question", "target": None, "inference_ms": 4}
    with patch("home_power_reference.resolve_requested_response", return_value=answer):
        scorer = Mock()
        assert resolve_confirmed_reference(raw, room(), [], None, scorer) == answer
        scorer.assert_not_called()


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


def test_reference_is_scored_once_and_receipt_order_does_not_change_its_question():
    snapshot = room()
    events = [dict(label="B", before=True, after=False), dict(label="A", before=False, after=True)]
    text = "撤回最后一笔"
    for reference, goals in (("previous", [False, True]), (0, [False, False]), (1, [True, True])):
        scorer = Mock(return_value=(reference, 187))
        for latest, expected in zip(("A", "B"), goals):
            result = resolve_power_reference(text, snapshot, events, latest, scorer)
            assert result == dict(action="review_restore", target="B" if expected else "A",
                                  target_power=expected, inference_ms=187)
        assert scorer.call_count == 2
        assert scorer.call_args_list[0] == scorer.call_args_list[1]
        assert scorer.call_args.args[0]["员工原话"] == text


def test_power_reference_does_not_invent_a_receipt_or_reuse_a_stale_one():
    snapshot = room()
    scorer = Mock(return_value=("previous", 33))
    assert resolve_power_reference("反悔了", snapshot, [], None, scorer)["action"] == "clarify"
    obsolete = [dict(label="A", before=True, after=False)]
    assert resolve_power_reference("反悔了", snapshot, obsolete, "A", scorer)["action"] == "unavailable"
    for row in snapshot["devices"]:
        row["display_name"] = "同名"
    assert resolve_power_reference("恢复同名", snapshot, obsolete, "A", Mock(return_value=(0, 33)))["target"] is None


def test_current_reference_preserves_inventory_and_hold_does_not_write():
    text = "房里都有些什么"
    scorer = Mock(side_effect=[("current", 2), (False, 7), (ROOM_INVENTORY, 11)])
    assert resolve_power_reference(text, room(), [], None, scorer) == dict(
        action="list_devices", target="room", inference_ms=20)
    held = Mock(return_value=("hold", 13))
    assert resolve_power_reference("只解释做法", room(), [], None, held) == dict(
        action="clarify", target=None, inference_ms=13)
    held.assert_called_once()


def test_timed_history_only_resolves_a_receipt_for_an_immediate_request():
    event = [dict(label="B", before=True, after=False)]
    for timing, expected in (("now", "review_restore"), ("later", "clarify"), ("none", "clarify")):
        choose = Mock(side_effect=[("history", 10), (timing, 12), ("previous", 14)])
        result = state_source_proposal("还原操作", room(), event, "B", choose, recover=historical_reference)
        assert result["action"] == expected
        assert result["inference_ms"] == (36 if timing == "now" else 22)
    disagree = Mock(side_effect=[("history", 10), ("now", 12), ("current", 14)])
    result = state_source_proposal("还原操作", room(), event, "B", disagree, recover=historical_reference)
    assert result == dict(target=None, action="clarify", inference_ms=36)


def test_split_reference_uses_latest_only_when_the_reference_kind_is_previous():
    from home_power_reference import resolve_split_reference

    snapshot = room()
    snapshot["devices"][0]["display_name"] = "布灯"
    snapshot["devices"][1]["display_name"] = "石灯"
    events = [dict(label="A", before=False, after=True), dict(label="B", before=True, after=False)]
    for latest in ("A", "B"):
        text = "把石灯那次还原"
        named = Mock(side_effect=[("named", 3), (1, 5)])
        answer = resolve_split_reference(text, snapshot, events, latest, named)
        assert (answer["target"], answer["target_power"], answer["inference_ms"]) == ("B", True, 8)
        assert all(args.args[0] == {"员工原话": text} for args in named.call_args_list)
        recent = Mock(return_value=("previous", 4))
        answer = resolve_split_reference("撤掉最后一步", snapshot, events, latest, recent)
        assert (answer["target"], answer["target_power"]) == (latest, latest == "B")
        recent.assert_called_once()
    unknown = Mock(side_effect=[("named", 3), ("unknown", 5)])
    assert resolve_split_reference("还原门外的灯", snapshot, events, "A", unknown)["action"] == "clarify"



def test_two_orders_must_agree_on_which_receipt_to_use():
    choose = Mock(side_effect=[(1, 8), ("previous", 6)])
    result = historical_reference("撤回电源变更", room()["devices"], [dict(label="B", before=True, after=False)],
                                  "B", choose, check_order=True)
    assert result == dict(target=None, action="clarify", inference_ms=14)
    assert list(choose.call_args_list[0].args[2]) == list(reversed(choose.call_args_list[1].args[2]))


def test_only_a_valid_undo_proposal_needs_a_response_decision():
    from home_power_reference import resolve_requested_response

    raw = " 如果用回上次的开关状态，具体怎么办？ "
    events = [dict(label="B", before=True, after=False)]
    for response, expected in (("explain", "question"), ("hold", "clarify"), (None, "clarify"), ("act", "review_restore")):
        choose = Mock(side_effect=[("previous", 5), (response, 7)])
        plan = resolve_requested_response(raw, room(), events, "B", choose)
        assert plan["action"] == expected and plan["inference_ms"] == 12
        assert all(call.args[0] == {"员工原话": raw} for call in choose.call_args_list)
        if response == "act":
            assert plan["target"] == "B" and plan["target_power"] is True
        else:
            assert plan["target"] is None and "target_power" not in plan
    missing = Mock(return_value=("previous", 5))
    assert resolve_requested_response(raw, room(), [], None, missing)["action"] == "clarify"
    missing.assert_called_once()


def test_catalog_reference_rechecks_a_conflict_with_the_raw_request_and_real_receipts():
    from home_power_reference import resolve_catalog_reference

    data = room()
    data["devices"][0]["display_name"] = "苔灯"
    data["devices"][1]["display_name"] = "麦灯"
    data["devices"][0]["demo_lamp"] = True
    receipts = [dict(label="A", before=False, after=True), dict(label="B", before=True, after=False)]
    plan = dict(action="review_restore", target="B", target_power=True, inference_ms=5)
    with patch("home_power_reference.resolve_requested_response", return_value=plan):
        for raw, vote, expected in [
            (" 麦灯照旧，把苔灯的开关退回去。 ", 0, "A"),
            ("我只是以苔灯为例，请撤掉全房的最后一次。", "previous", "B"),
            ("恢复演示灯最近那次开关", 0, "A"),
            ("苔灯和麦灯还没选定", "unresolved", None),
            ("苔灯和麦灯还没选定", True, None),
        ]:
            scorer = Mock(return_value=(vote, 8))
            result = resolve_catalog_reference(raw, data, receipts, "B", scorer)
            assert (result["target"], result["inference_ms"]) == (expected, 13)
            if expected:
                assert result["target_power"] is (expected == "B")
            assert scorer.call_args.args[0]["员工原话"] == raw
        for raw in ("撤掉全房最后那次", "还原麦灯的开关"):
            scorer = Mock()
            assert resolve_catalog_reference(raw, data, receipts, "B", scorer) == plan
            scorer.assert_not_called()
        data["devices"][0]["online"] = False
        assert resolve_catalog_reference("还原苔灯", data, receipts, "B", Mock(return_value=(0, 8)))["action"] == "unavailable"
        data["devices"][0]["display_name"] = "麦灯"
        assert resolve_catalog_reference("还原麦灯", data, receipts, "B", Mock(return_value=(0, 8)))["action"] == "clarify"


def test_scope_training_keeps_names_in_the_prompt_and_rejects_overlap():
    import json
    import pytest
    from home_undo_catalog_training import build

    previous = [{"state": json.dumps({"员工原话": f"旧请求{i}"})} for i in range(128)]
    rows, unique = build(previous, set())
    assert unique > 128
    assert (rows, unique) == build(previous, set())
    grounded = [r for r in rows if "原话中出现的灯名" in json.loads(r["state"])]
    assert len(grounded) == 192
    for row in grounded:
        state = json.loads(row["state"])
        assert all(name in state["员工原话"] for name in state["原话中出现的灯名"])
        prompt, = row["questions"]
        assert 0 <= prompt["gold"] < len(prompt["options"])
    with pytest.raises(ValueError, match="overlap"):
        build(previous, {json.loads(grounded[0]["state"])["员工原话"]})


def test_specialist_scores_only_a_conflicting_recovery_scope():
    from home_power_reference import resolve_catalog_reference

    observed = room()
    observed["devices"][0]["display_name"] = "方灯"
    observed["devices"][1]["display_name"] = "圆灯"
    receipts = [dict(label="A", before=False, after=True), dict(label="B", before=True, after=False)]
    general = Mock(side_effect=[("previous", 2), ("act", 3)])
    specialist = Mock(return_value=(0, 7))
    raw = "把方灯上一次开关撤回"
    result = resolve_catalog_reference(raw, observed, receipts, "B", general, scope_choose=specialist)
    assert result == dict(target="A", action="review_restore", target_power=False, inference_ms=12)
    assert general.call_count == 2 and specialist.call_count == 1
    assert specialist.call_args.args[0] == {"员工原话": raw, "原话中出现的灯名": ["方灯"]}
    general = Mock(return_value=("hold", 3))
    specialist.reset_mock()
    assert resolve_catalog_reference("先别改方灯", observed, receipts, "B", general,
                                     scope_choose=specialist)["action"] == "clarify"
    specialist.assert_not_called()
