from itertools import combinations

import pytest

from home_lamp_set import decision_from_votes, decision_questions, reversed_options, set_question
from home_lamp_relation import review_group_partition


LIGHTS = {"a": "台灯", "b": "壁灯1", "c": "壁灯2", "d": "吊灯"}


def test_small_room_supplies_every_exact_subset_and_abstention():
    raw = "壁灯保持原样，关掉其他灯。"
    state, question, choices = set_question(raw, LIGHTS)
    assert state["员工原话"] == raw
    assert set(choices) == {ids for n in range(5) for ids in combinations(LIGHTS, n)}
    for group, label in choices.items():
        if group:
            assert all(name in label for name in LIGHTS.values())
    assert list(reversed_options((state, question, choices))[2]) == list(reversed(choices))
    assert dict(set_question(raw, dict(reversed(LIGHTS.items())))[2]).keys() == choices.keys()


@pytest.mark.parametrize("lights", [{}, {"a": "重复", "b": "重复"}, {k: k for k in "abcde"}])
def test_rejects_unrepresentable_set(lights):
    with pytest.raises(ValueError):
        set_question("改变照明", lights)


def test_member_plan_requires_a_uniform_direction_and_full_decision():
    values = ["turn_off", "turn_off", "keep", "keep", "turn_off"]
    assert decision_from_votes("member", LIGHTS, values) == ("turn_off", ["a", "d"])
    for invalid in ("turn_on", "none", None):
        assert decision_from_votes("member", LIGHTS, [*values[:-1], invalid]) == (None, [])
    questions = decision_questions("请关台灯和吊灯。", LIGHTS, "member")
    assert len(questions) == 1 + len(LIGHTS)
    assert all(q[0]["员工原话"] == "请关台灯和吊灯。" for q in questions)


def test_room_review_binds_the_opposite_pair_to_the_original_request():
    room = {"devices": [{"label": k, "display_name": v, "product_type": 3} for k, v in LIGHTS.items()]}
    first = {"target": "group", "action": "turn_on", "group": "other", "members": ["d", "a"], "inference_ms": 10}
    raw = "台灯和吊灯不要动，只开两盏壁灯。"

    def prefer_wall(questions):
        left, right = questions
        assert left[0] == right[0] == {"员工原话": raw}
        assert left[2]["second"] == right[2]["first"]
        return iter(["second", "first"]), 22

    assert review_group_partition(raw, room, first, prefer_wall) == {
        "target": "group", "action": "turn_on", "group": "全部壁灯", "members": ["b", "c"], "inference_ms": 32}
    disagree = lambda _: (["first", "first"], 11)
    assert review_group_partition(raw, room, first, disagree) == {
        "target": "clarify", "action": "clarify", "inference_ms": 21}


def test_no_extra_vote_for_reads_or_whole_room_power():
    room = {"devices": [{"label": k, "display_name": v, "product_type": 3} for k, v in LIGHTS.items()]}
    for plan in ({"target": "room", "action": "list_devices"},
                 {"target": "group", "action": "turn_off", "members": list(LIGHTS), "inference_ms": 10}):
        assert review_group_partition("员工原话", room, plan, lambda _: pytest.fail("unused")) is plan
