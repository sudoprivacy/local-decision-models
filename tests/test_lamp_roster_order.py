"""Roster order may change the prompt but never the raw message or physical identity."""
from itertools import permutations
import json

import pytest

from lamp_reference_partitions import ordered_questions, paired_questions, score_views


def choice(index, count=3):
    return {"probs": [float(k == index) for k in range(count)]}


@pytest.mark.parametrize("order", ["reference", "name"])
@pytest.mark.parametrize("text", [
    "  不要动地灯和壁光1，关掉其余的灯  ",
    "请告诉我怎么同时打开地灯和壁光1",
    "先别开壁光1和地灯",
])
def test_two_distinct_references_are_independent_of_discovery_order(text, order):
    names = ["壁光1", "壁光2", "阅读灯", "地灯"]
    q = ordered_questions(text, names, order)
    for roster in permutations(names):
        assert ordered_questions(text, roster, order) == q
    a, b = (json.loads(item["messages"][0]["content"]) for item in q)
    assert a["员工原话"] == b["员工原话"] == text
    assert a["可直接开关的房间灯具"] == b["可直接开关的房间灯具"][::-1]
    assert sorted(a["可直接开关的房间灯具"]) == sorted(names)
    assert q[0]["questions"] == q[1]["questions"]
    assert len(q[0]["questions"]) == 4


@pytest.mark.parametrize("order", ["reference", "name"])
def test_preserve_members_and_project_back_to_actual_order(order):
    names = ["壁光2", "地灯", "阅读灯", "壁光1"]
    text = "地灯和壁光1保持，其余的关掉"
    q = ordered_questions(text, names, order)
    assert len(q) == 2
    target = [choice(0, 4), choice(0), choice(0), choice(2)]
    assert score_views(text, names, [target, target])["stable"] == "-.-."
    assert score_views(text, names, [target, target[:-1] + [choice(1)]])["stable"] is None
    assert score_views(text, names, [target, [choice(2, 4)] + target[1:]])["stable"] is None


@pytest.mark.parametrize("text", ["所有灯都别打开", "打开全部", "除了地灯都关掉", "打开壁光"])
def test_roster_without_two_distinct_references_is_unchanged(text):
    names = ["壁光2", "地灯", "阅读灯", "壁光1"]
    for order in ("reference", "name"):
        assert ordered_questions(text, names, order) == paired_questions(text, names)


def test_overlapping_class_and_single_reference_do_not_duplicate_targets():
    names = ["壁光2", "地灯", "阅读灯", "壁光1"]
    q = ordered_questions("壁光全开，但是壁光2别动", names, "reference")
    assert json.loads(q[0]["messages"][0]["content"])["可直接开关的房间灯具"] == ["壁光1", "壁光2", "地灯", "阅读灯"]
    with pytest.raises(ValueError):
        ordered_questions("操作灯光", names, "random")
    with pytest.raises(ValueError):
        ordered_questions("打开壁光123", names, "reference")


def test_group_reader_requires_two_complete_views_even_when_named_devices_are_adjacent():
    from home_partition_vote import group_members

    names = ["壁光2", "地灯", "阅读灯", "壁光1"]
    text = "地灯和壁光1保持，其余的关掉"
    target = [choice(0, 4), choice(0), choice(0), choice(2)]

    def infer(questions):
        assert questions == ordered_questions(text, names, "name")
        return [target, target]

    def partial(_):
        one = [choice(0, 4), choice(1), choice(0), choice(0)]
        return [one, one]

    assert group_members(text, names, infer)[0] == ["turn_off", "preserve", "turn_off", "preserve"]
    assert group_members(text, names, partial)[0] == ["unclear"] * 4
