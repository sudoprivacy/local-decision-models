from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_lamp_group_menu import complete_plan_question


def room(names):
    return {"devices": [
        {"product_type": 3, "label": str(i), "display_name": name}
        for i, name in enumerate(names)
    ]}


def test_room_inventory_defines_subsets_and_preserves_the_original_instruction():
    snapshot = room(["廊灯1", "吊灯", "廊灯2", "壁灯"])
    text = "  只开廊灯，其他照旧。  "
    state, _, options = complete_plan_question(text, snapshot)
    assert state["员工原话"] == text
    assert (("0", "2"), "turn_on") in options
    assert (("0", "1", "2"), "turn_off") in options
    assert "其余灯（吊灯、壁灯）保持原样" in options[(("0", "2"), "turn_on")]
    assert len(options) <= 16 and None in options
    reordered = {"devices": list(reversed(snapshot["devices"]))}
    assert set(complete_plan_question(text, reordered)[2]) == set(options)


def test_no_partial_truncation_or_duplicate_identities():
    for snapshot in (room(["门灯"]), room(["门灯", "门灯"]), room([f"灯{chr(65+i)}" for i in range(10)])):
        assert complete_plan_question("原话", snapshot) is None


@pytest.mark.parametrize("count", [4, 6])
def test_unresolved_votes_only_consider_a_complete_plan_when_enabled(count):
    from home_lamp_catalog_power import recover_power_group

    names = ["廊灯1", "廊灯2", "壁灯1", "壁灯2", "廊灯3", "落地灯"][:count]
    snapshot = room(names)
    ids = tuple(str(i) for i, name in enumerate(names) if name.startswith("廊灯"))
    raw = "请只关闭廊灯。"
    calls = []

    def choose(specs):
        calls.append(len(specs))
        assert all(state["员工原话"] == raw for state, _, _ in specs)
        if len(specs) == 2:
            return iter(((), ())), 4
        assert (ids, "turn_off") in specs[0][2]
        return iter([(ids, "turn_off")]), 12

    direct_cost = 4 if count == 4 else 0
    assert recover_power_group(raw, snapshot, choose) == (None, direct_cost)
    calls.clear()
    plan, ms = recover_power_group(raw, snapshot, choose, complete_plan=True)
    assert calls == ([2, 1] if count == 4 else [1])
    assert ms == direct_cost + 12
    assert plan == {"target": "group", "action": "turn_off", "group": "全部廊灯", "members": list(ids)}


def test_unknown_result_does_not_produce_a_proposal():
    from home_lamp_catalog_power import recover_power_group

    snapshot = room(["阅读灯1", "阅读灯2", "门灯", "吊灯"])
    def choose(specs):
        return (iter(((), ())) if len(specs) == 2 else iter([(("unregistered",), "turn_on")])), 1
    with pytest.raises(ValueError, match="Unknown group power plan"):
        recover_power_group("开灯", snapshot, choose, complete_plan=True)


def test_confirmed_direction_votes_do_not_need_another_model_request():
    from home_lamp_catalog_power import recover_power_group

    snapshot = room(["廊灯1", "廊灯2", "壁灯", "落地灯"])
    calls = []
    def choose(specs):
        calls.append(len(specs))
        return iter((("廊灯1", "廊灯2"), ())), 17
    plan, elapsed = recover_power_group("打开廊灯", snapshot, choose, complete_plan=True)
    assert calls == [2] and elapsed == 17
    assert plan == {"target": "group", "action": "turn_on", "group": "全部廊灯", "members": ["0", "1"]}


def test_complete_plan_can_decline_an_unresolved_request():
    from home_lamp_catalog_power import recover_power_group

    snapshot = room(["廊灯1", "廊灯2", "壁灯", "落地灯"])
    def choose(specs):
        return (iter(((), ())) if len(specs) == 2 else iter((None,))), 5
    assert recover_power_group("以后再说", snapshot, choose, complete_plan=True) == (None, 10)
