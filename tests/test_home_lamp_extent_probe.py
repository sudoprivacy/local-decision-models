from copy import deepcopy

import pytest
from home_lamp_extent_probe import agrees, extent_questions


def inventory(names):
    return [{"display_name": n, "label": str(i), "product_type": 3} for i, n in enumerate(names)]


def test_mixtures_are_available_without_nominating_a_family():
    text = "  原话保持原样  "
    rows = inventory(["玄关灯1", "床头灯", "玄关灯2", "主灯"])
    before = deepcopy(rows)
    first, last = extent_questions(text, rows)
    assert before == rows and set(first[2]) == set(last[2]) and len(first[2]) == 8
    assert list(first[0]["各类灯具的完整名单"]) == list(reversed(list(last[0]["各类灯具的完整名单"])))
    for state, _, options in (first, last):
        assert state["员工原话"] == text
        assert ("玄关灯1", "玄关灯2") in options
        assert ("玄关灯1",) not in options and () in options
        assert tuple(sorted(["玄关灯1", "玄关灯2", "床头灯"])) in options
        assert tuple(sorted(row["display_name"] for row in rows)) in options


def test_at_most_16_options_and_matching_both_orders():
    rows = inventory(list("甲乙丙丁"))
    assert len(extent_questions("测试", rows)[0][2]) == 16
    family = ("a", "b")
    assert agrees(["b", "a"], iter([family, family]))
    for answers in ([family], [family, ()], [(), family], [family, ("a", "b", "c")]):
        assert not agrees(family, answers)
    assert not agrees([], [(), ()])


@pytest.mark.parametrize("names", [["同灯", "同灯"], ["甲1", "甲2"], ["灯", "灯2", "乙"], ["1", "乙"],
                                   list("甲乙丙丁戊")])
def test_unrepresentable_inventories(names):
    with pytest.raises(ValueError):
        extent_questions("测试", inventory(names))
