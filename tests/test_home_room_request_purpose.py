import json
from unittest.mock import Mock

import home_room_request_purpose as purpose
import pytest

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
                                    ground_kelvin=False, choose_pair=None, model_kelvin=False, panel_purpose=None,
                                    lamp_members=False, member_batch=None, use_member_direction=False, group_pair=None, direction_pair=None)


def test_operate_skips_inventory_scoring_and_keeps_group_selection(monkeypatch):
    selector = Mock(return_value={"target": "灯1", "action": "turn_on", "inference_ms": 8})
    monkeypatch.setattr(purpose, "select_room_action", selector)
    choose = Mock(return_value=("operate", 6))
    member_batch = Mock()
    result = purpose.select_purpose_action(RAW, ROOM, [], None, choose, ground_kelvin=True, member_batch=member_batch)
    assert result["inference_ms"] == 14
    selector.assert_called_once_with(RAW, ROOM, choose, include_inventory=False, include_groups=True,
                                    ground_kelvin=True, choose_pair=None, model_kelvin=False, panel_purpose=None,
                                    lamp_members=False, member_batch=member_batch, use_member_direction=False, group_pair=None, direction_pair=None)


@pytest.mark.parametrize(("power", "action"), [(True, "turn_on"), (False, "turn_off")])
def test_satisfied_scored_power_goal_does_not_reopen_brightness_selection(monkeypatch, power, action):
    room = {"observed_at": ROOM["observed_at"], "devices": [{"label": "床头灯", "product_type": 3, "online": True,
                         "state": {"power": power, "brightness_percent": 80}}]}
    monkeypatch.setattr(purpose, "select_room_action", Mock(return_value={
        "target": "床头灯", "action": action, "inference_ms": 5}))
    intent = Mock(return_value=("operate", 2))
    other_scores = Mock(side_effect=AssertionError("Requested power is already satisfied"))
    plan = purpose.select_purpose_action("我的要求", room, [], None, other_scores, choose_purpose=intent,
                                         use_member_direction=True, brightness_request={"step_pp": 10, "amounts": []})
    assert plan == {"target": "床头灯", "action": "keep", "inference_ms": 7}


@pytest.mark.parametrize("votes,agree,quantity,expected", [
    (["turn_on", "preserve"], True, False, "keep"),
    (["turn_on", "turn_on"], True, False, "clarify"),
    (["preserve", "turn_on"], True, False, "clarify"),
    (["turn_off", "preserve"], True, False, "clarify"),
    (["turn_on"], True, False, "clarify"),
    (["turn_on", "preserve"], False, False, "clarify"),
    (["turn_on", "preserve"], True, True, "clarify"),
])
def test_repeated_power_only_preserves_the_same_lit_lamp(monkeypatch, votes, agree, quantity, expected):
    room = {"observed_at": ROOM["observed_at"], "devices": [
        {"label": name, "product_type": 3, "online": True, "state": {"power": True, "brightness_percent": 70}}
        for name in ("灯甲", "灯乙")]}
    monkeypatch.setattr(purpose, "select_room_action", Mock(return_value={
        "target": "灯甲", "action": "keep", "inference_ms": 5}))
    members = Mock(return_value=(votes, 13))
    amounts = [{"literal": "20%", "value": 20}] if quantity else []
    raw = "灯甲调高20%" if quantity else "灯甲帮我开一下"
    plan = purpose.select_purpose_action(
        raw, room, [], None, Mock(return_value=("up_default", 3)), choose_purpose=Mock(return_value=("operate", 2)),
        use_member_direction=True, member_batch=members, brightness_request={"step_pp": 10, "amounts": amounts},
        corroborate_on=lambda: agree)
    if agree and not quantity:
        members.assert_called_once_with(raw, ["灯甲", "灯乙"])
    else:
        members.assert_not_called()
    assert plan == {"target": "灯甲", "action": expected, "inference_ms": 23 if agree and not quantity else 10}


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


@pytest.mark.parametrize("reverse", [False, True])
def test_read_target_vote_keeps_full_observations_and_skips_only_the_catalog(reverse):
    from copy import deepcopy

    from home_room_selection import ROOM_INVENTORY, room_state

    raw = "  请帮我看看现在哪盏灯亮着？  "
    room = {"observed_at": "2026-12-11T00:00:00Z", "devices": [
        {"label": "甲", "product_type": 3, "online": True, "state": {"power": True, "brightness_percent": 66},
         "display_name": "工作灯", "demo_lamp": True},
        {"label": "乙", "product_type": 3, "online": False, "state": {"power": True}},
        {"label": "丙", "product_type": 7, "online": True,
         "state": {"channel_power": {"1": False, "2": None}, "backlight_on": True}},
        {"label": "丁", "product_type": 138, "online": True, "state": {"illuminance_lux": 0}},
    ]}
    if reverse:
        room["devices"].reverse()
    before = deepcopy(room)
    full, _ = room_state(room)
    expected = {key: value for key, value in full.items() if key != "各类型能力"}

    def choose(inputs, question, options):
        assert inputs == {**expected, "用户原话": raw}
        assert list(inputs) == ["网关读取时间", "设备", "说明", "用户原话"]
        assert list(inputs["设备"]) == [device["label"] for device in room["devices"]]
        assert list(options) == [*inputs["设备"], ROOM_INVENTORY, None]
        return "甲", 11

    assert purpose.select_read_action(raw, room, choose, omit_read_catalog=True) == {
        "target": "甲", "action": "read", "inference_ms": 11,
    }
    assert room == before


def test_catalog_omission_cannot_change_a_control_vote_or_override_tables():
    from home_room_selection import select_room_action

    choose = Mock()
    with pytest.raises(ValueError, match="catalog omission"):
        select_room_action(RAW, ROOM, choose, omit_read_catalog=True)
    with pytest.raises(ValueError, match="catalog omission"):
        purpose.select_read_action(RAW, ROOM, choose, compact=True, omit_read_catalog=True)
    choose.assert_not_called()


@pytest.mark.parametrize("intent", ["read", "hold"])
@pytest.mark.parametrize("readout", ["read_lux", "read_motion"])
def test_experimental_target_keeps_second_sensor_vote_intact(intent, readout):
    room = {"observed_at": ROOM["observed_at"], "devices": [
        {"label": "采光点", "product_type": 138, "online": True,
         "state": {"motion_detected": False, "illuminance_lux": 0}},
    ]}
    raw = "  采光点呢？  "
    calls = []
    for shorter in (False, True):
        model = Mock(side_effect=[("采光点", 3), (readout, 4)])
        purpose_votes = Mock(side_effect=[(intent, 2), (True, 5)])
        result = purpose.select_purpose_action(
            raw, room, [], None, model, score_reads_together=True,
            choose_purpose=purpose_votes, review_inventory=True, omit_read_catalog=shorter,
        )
        if intent == "read":
            assert result == {"target": "采光点", "action": readout, "inference_ms": 9}
        else:
            # The inventory review can override a hold only to list the room.
            assert result == {"target": None, "action": "hold", "inference_ms": 14}
        first, second = model.call_args_list
        assert ("各类型能力" in first.args[0]) is not shorter
        assert first.args[0]["用户原话"] == raw
        calls.append(second)
    assert calls[0] == calls[1]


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


@pytest.mark.parametrize("kind,first,second,expected", [
    (138, "clarify", "read_lux", {"action": "read_lux"}),
    (138, "clarify", "clarify", {"action": "clarify"}),
    (13, "unspecified", "2", {"action": "read", "panel_part": "channel", "channel": 2}),
    (7, "unspecified", "3", {"action": "clarify"}),
    (7, "unspecified", "backlight", {"action": "clarify"}),
])
def test_clarified_read_component_uses_original_text_and_registered_capability(kind, first, second, expected):
    from home_room_selection import read_selected_device
    text = "  请核对这个部件的读数。  "
    target = "测试设备"
    state = {"设备": {target: {"在线": True, "网关名称": "测试别名", "channel_power": {"2": False}}}}
    votes = []
    def choose(inputs, question, options):
        votes.append(inputs)
        vote = first if len(votes) == 1 else second
        assert vote in options
        return vote, 5
    result = read_selected_device(text, target, state, {target: kind}, choose, 8)
    assert result == {"target": target, "inference_ms": 18, **expected}
    assert votes[1] == {"员工原话": text}


def test_offline_panel_does_not_retry_read_component():
    from home_room_selection import read_selected_device
    choose = Mock(return_value=("unspecified", 5))
    result = read_selected_device("请查状态", "面板", {"设备": {"面板": {"在线": False}}}, {"面板": 13}, choose, 8)
    assert result == {"target": "面板", "action": "clarify", "inference_ms": 13}
    assert choose.call_count == 1


@pytest.mark.parametrize("text,part,agrees", [
    ("看下单开２的第２路", "2", True),
    ("单开２第０路触点的状态呢", "2", False),
    ("通道八的状态", "1", False),
    ("查一下第三路", "backlight", False),
    ("查一下第一、二路", "2", False),
    ("查一下第-1路", "1", False),
    ("查一下1.5号输出", "1", False),
    ("单开２的背光开着吗", "backlight", True),
    ("查看２号输出触点", "2", True),
])
def test_literal_channel_is_checked_after_model_selection(text, part, agrees):
    from home_room_contact import channel_address_matches
    assert channel_address_matches(text, ("单开2", "面板4"), part) is agrees


def test_first_model_choice_cannot_report_channel_two_for_explicit_channel_eight():
    from home_room_selection import read_selected_device
    target = "双路测试面板"
    state = {"设备": {target: {"在线": True, "网关名称": "面板1", "channel_power": {"1": False, "2": True}}}}
    choose = Mock(return_value=("2", 4))
    result = read_selected_device("查查面板1第8路触点现在是通还是断。", target, state, {target: 13}, choose, 12)
    assert result == {"target": target, "action": "clarify", "inference_ms": 16}
    assert choose.call_count == 1


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("goal", ["read", "hold", "help"])
def test_inventory_vote_never_matches_operating_commands(monkeypatch, compact, goal):
    import home_room_selection as selection

    raw = "  现在请把灯1的亮度设为50%  "
    reject = Mock(side_effect=AssertionError("read vote cannot use a command recognizer"))
    monkeypatch.setattr(selection, "lamp_setting", reject)
    monkeypatch.setattr(selection, "select_power_group", reject)
    monkeypatch.setattr(selection, "CONTACT_REQUEST", reject)
    votes = [(goal, 2)] if goal == "read" else [(goal, 2), (True, 3)]
    intent = Mock(side_effect=votes)

    def choose(inputs, question, choices):
        assert inputs["用户原话"] == raw
        assert ("设备表" in inputs) is compact
        assert set(choices) == {r["label"] for r in ROOM["devices"]} | {("room", "list_devices"), None}
        assert "原话中精确点名的灯" not in inputs
        return ("room", "list_devices"), 5

    answer = purpose.select_purpose_action(raw, ROOM, COMPLETED, "灯1", choose, choose_purpose=intent,
                                           score_reads_together=True, review_inventory=True, compact_reads=compact)
    assert answer == {"target": "room", "action": "list_devices", "inference_ms": 7 if goal == "read" else 10}
    assert all(call.args[0]["员工原话"] == raw for call in intent.call_args_list)
    reject.assert_not_called()


def test_read_tables_round_trip_aliases_optional_capabilities_and_unknowns():
    from home_room_selection import read_target_tables, room_state

    room = {"observed_at": ROOM["observed_at"], "devices": [
        {"label": "a", "product_type": 3, "display_name": "主灯", "demo_lamp": True, "online": True,
         "state": {"power": False, "brightness_percent": 40}},
        {"label": "b", "product_type": 3, "online": False, "state": {"power": True}},
        {"label": "c", "product_type": 3, "online": None, "state": {}},
        {"label": "d", "product_type": 13, "online": True, "state": {"channel_power": {"1": True}}},
        {"label": "e", "product_type": 13, "online": True,
         "state": {"channel_power": {"2": None}, "backlight_on": False}},
    ]}
    state, _ = room_state(room)
    tables = read_target_tables(state)
    assert tables["网关读取时间"] == room["observed_at"]
    assert tables["说明"] == state["说明"] and "各类型能力" not in tables
    unpacked = {}
    for table in tables["设备表"]:
        assert table["列"][0] == "标签"
        for label, *values in table["读数"]:
            assert label not in unpacked
            unpacked[label] = {"类型": table["类型"], **dict(zip(table["列"][1:], values, strict=True))}
    assert unpacked == state["设备"]
    assert unpacked["b"]["power"] is None and unpacked["c"]["在线"] is None


def test_invalid_direct_read_vote_cannot_fall_through_to_write():
    from home_room_selection import select_room_action

    choose = Mock(return_value=("turn_on", 3))
    with pytest.raises(ValueError, match="unknown room read target"):
        purpose.select_read_action(RAW, ROOM, choose, compact=True)
    assert choose.call_count == 1
    with pytest.raises(ValueError, match="read-only inventory"):
        select_room_action(RAW, ROOM, choose, direct_read_target=True, panel_purpose="operate")
    with pytest.raises(ValueError, match="compact tables"):
        select_room_action(RAW, ROOM, choose, compact_read=True)
    assert choose.call_count == 1


def test_employee_read_preserves_original_room_context_for_multiple_sensors():
    sensors = {"observed_at": ROOM["observed_at"], "devices": [
        {"label": f"传感器{n}", "display_name": f"采光点{3 - n}", "product_type": 138, "online": True,
         "state": {"illuminance_lux": value}} for n, value in [(1, 7), (2, 0)]
    ]}
    raw = "现在房间的光线如何？"
    inputs, _ = purpose.room_state(sensors)
    votes = Mock(side_effect=[("传感器2", 3), ("read_lux", 4)])
    result = purpose.select_purpose_action(raw, sensors, [], None, votes, score_reads_together=True,
                                           choose_purpose=Mock(return_value=("read", 2)))
    assert votes.call_args_list[0].args[0] == {**inputs, "用户原话": raw}
    assert result == {"target": "传感器2", "action": "read_lux", "inference_ms": 9}
