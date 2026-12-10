import sys
from pathlib import Path

import pytest


@pytest.fixture
def room(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    names = ["廊灯1", "廊灯2", "桌灯", "门灯"]
    rows = [dict(label=f"lamp{i}", product_type=3, display_name=name, online=True, state={"power": False})
            for i, name in enumerate(names)]
    rows.extend(dict(label=f"panel{i}", product_type=13, online=True, state={"channel_power": {"1": False}})
                for i in range(2))
    return {"devices": rows, "observed_at": "2026-01-11T09:00:00Z"}


@pytest.mark.parametrize("reverse", [True, False])
def test_partition_reaches_scorer_and_excluded_lamp_is_absent(room, reverse):
    from home_room_selection import select_room_action

    raw = "书上这句任意措辞会原样交给模型"
    if reverse:
        room["devices"].reverse()
    room["devices"][1]["online"] = False

    def choose(state, question, options):
        assert state["员工原话"] == raw and len(options) == 16
        selected = ("保留桌灯", "turn_off")
        targets, kept = options[selected].split("。保持原状：")
        assert kept == "桌灯" and "桌灯" not in targets
        for name in ("廊灯1", "廊灯2", "门灯"):
            assert name in targets
        return selected, 8

    result = select_room_action(raw, room, choose, include_groups=True)
    assert set(result["members"]) == {"lamp0", "lamp1", "lamp3"}
    assert (result["action"], result["inference_ms"]) == ("turn_off", 8)


@pytest.mark.parametrize("decision", ["help", "hold"])
def test_model_can_decline_group_without_asking_for_a_device(room, decision):
    from home_room_selection import select_room_action

    raw = "保留这项要求，先交流一下。"
    def choose(state, question, choices):
        assert state["员工原话"] == raw and decision in choices
        return decision, 11

    result = select_room_action(raw, room, choose, include_groups=True)
    assert result == {"target": "clarify", "action": "clarify", "request_purpose": decision, "inference_ms": 11}


def test_original_request_scores_device_inventory_after_other(room):
    from home_room_selection import ROOM_INVENTORY, select_room_action

    raw = "能替我盘点下这里吗"
    answers = iter(("other", ROOM_INVENTORY))
    def choose(state, question, choices):
        assert state.get("员工原话", state.get("用户原话")) == raw
        answer = next(answers)
        assert answer in choices
        return answer, 5

    assert select_room_action(raw, room, choose, include_groups=True) == {
        "target": "room", "action": "list_devices", "inference_ms": 10}


def test_mixed_room_preserves_non_lamp_groups(room):
    from home_room_selection import select_room_action

    answers = iter(("contacts", 13, "close_contact"))
    def choose(state, question, options):
        answer = next(answers)
        assert answer in options
        return answer, 3

    result = select_room_action("合上那几组面板触点", room, choose, include_groups=True)
    assert result["members"] == ["panel0", "panel1"]
    assert result["action"] == "close_contact" and result["inference_ms"] == 9


def test_room_with_too_many_options_can_use_previous_selector(room):
    from home_room_lamp_sets import joint_question, lamp_scopes
    names = [f"灯-{i}" for i in range(8)]
    assert joint_question("哪些灯", names, lamp_scopes(names), False) is None


def test_scope_review_compares_single_lamp_with_its_complement(room):
    from home_lamp_scope_review import select_room_action

    raw = "只打开桌灯"
    answers = iter([("保留桌灯", "turn_on"), ("single", "桌灯")])
    def choose(state, question, options):
        assert state["员工原话"] == raw
        selection = next(answers)
        assert selection in options
        if selection[0] == "single":
            assert ("group", "保留桌灯") in options
            assert all(("single", name) in options for name in ("廊灯1", "廊灯2", "桌灯", "门灯"))
        return selection, 7

    assert select_room_action(raw, room, choose) == {"target": "lamp2", "action": "turn_on", "inference_ms": 14}
