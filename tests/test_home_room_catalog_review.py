from functools import partial

import pytest

from home_room_group_review import catalog_question, review_lamp_scope
from home_room_selection import select_power_group


def fixture(names):
    return {"devices": [{"label": f"L{i}", "product_type": 3, "display_name": n} for i, n in enumerate(names)]}


@pytest.mark.parametrize("second, expected", [(("L0","L1"), "turn_off"), (("L2","L3"), "clarify"), ("other", "clarify")])
def test_reselection_requires_both_votes_to_match_the_initial_members(second, expected):
    raw = "  这句测试用的员工原话不能被改写。  "
    room = fixture(["一排1", "一排2", "台灯", "阅读灯"])

    def choose(state, prompt, options):
        assert state["员工原话"] == raw and "lamp" in options
        return "lamp", 2

    def members(text, names):
        assert text == raw and len(names) == 4
        return ["turn_off", "turn_off", "preserve", "preserve"], 7

    def batch(pair):
        first, backward = pair
        assert first[0]["员工原话"] == backward[0]["员工原话"] == raw
        assert first[0]["房间登记的全部灯具"] == list(reversed(backward[0]["房间登记的全部灯具"]))
        assert first[2] == backward[2]
        assert list(first[2]) != list(backward[2])
        return iter([("L0","L1"), second]), 5

    decision = select_power_group(raw, room, choose, member_batch=members, use_member_direction=True,
                                  catalog_review=partial(review_lamp_scope, batch=batch))
    assert decision["action"] == expected and decision["inference_ms"] == 14
    assert decision.get("members", []) == (["L0","L1"] if expected == "turn_off" else [])


def test_unrepresentable_catalog_preserves_existing_review():
    room = fixture([f"墙灯{chr(65+i)}" for i in range(10)])
    raw = "两盏一起操作。"
    called = []
    def choose(state, prompt, options):
        called.append(tuple(options))
        return ("lamp" if "lamp" in options else "different"), 1
    d = select_power_group(raw, room, choose, member_batch=lambda *_: (["turn_on"]*2+["preserve"]*8, 3),
                           use_member_direction=True, catalog_review=review_lamp_scope)
    assert len(called) == 2 and "exact" in called[-1]
    assert d == {"target": "clarify", "action": "clarify", "inference_ms": 5}


def test_duplicate_identifiers_cannot_form_a_catalog():
    room = fixture(["灯条1","灯条2","吊灯"])
    room["devices"].append(dict(room["devices"][0]))
    with pytest.raises(ValueError):
        catalog_question("打开那两盏", room, ["L0","L1"])


def test_single_member_registered_family_uses_its_original_review():
    room = fixture(["一排1", "一排2", "吊灯"])
    stages = iter(["lamp", "exact"])
    def choose(state, question, options):
        answer = next(stages)
        assert answer in options
        return answer, 1
    def misplaced_review(*args):
        pytest.fail("single-member family sent to multi-lamp cross-check")
    result = select_power_group("只关吊灯", room, choose,
                                member_batch=lambda *_: (["preserve", "preserve", "turn_off"], 3),
                                use_member_direction=True, catalog_review=misplaced_review)
    assert result["action"] == "turn_off" and result["members"] == ["L2"]
