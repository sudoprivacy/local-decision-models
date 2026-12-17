"""Room-wide votes may conflict with narrower inventory names. Test the complete review path."""
from unittest.mock import Mock

import pytest
from home_room_selection import review_whole_lamp_selection, room_power_groups, select_power_group


def room(*names):
    return {"devices": [{"label": str(i), "display_name": name, "product_type": 3}
                        for i, name in enumerate(names)]}


CATALOG = ("边柜灯1", "投射灯", "阅读灯", "边柜灯2")
FAMILY = frozenset(("边柜灯1", "边柜灯2"))


@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("direction", ["turn_on", "turn_off"])
@pytest.mark.parametrize("verdict", ["exact", "different"])
def test_shrink_requires_same_model_vote_and_then_an_exact_partition(together, direction, verdict):
    raw = "  只处理全部边柜灯  "
    calls = []

    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "lamp" in options:
            return "lamp", 2
        if "exact" in options:
            assert set(state["将被操作的全部设备"]) == FAMILY
            assert set(state["其余会保持原状的灯"]) == {"投射灯", "阅读灯"}
            assert calls == [["边柜灯", "投射灯", "阅读灯"], ["边柜灯", "阅读灯", "投射灯"]]
            return verdict, 3
        calls.append(list(state["按种类列出已登记的成员"]))
        assert set(options) == {FAMILY, frozenset(CATALOG), frozenset({"投射灯"}), frozenset({"阅读灯"}),
                                frozenset(CATALOG) - FAMILY, FAMILY | {"阅读灯"}, FAMILY | {"投射灯"}, frozenset()}
        return FAMILY, 5

    def pair(first, second):
        assert first[0]["员工原话"] == second[0]["员工原话"] == raw
        if "lamp" in first[2]:
            return iter(["lamp", direction]), 2
        assert first[0]["按种类列出已登记的成员"]["边柜灯"] == "边柜灯1、边柜灯2"
        assert second[0]["按种类列出已登记的成员"]["边柜灯"] == "边柜灯2、边柜灯1"
        return iter((choose(*first)[0], choose(*second)[0])), 6

    def members(user, names, **opts):
        assert user == raw and tuple(names) == CATALOG
        if together:
            assert opts["direction"]() == direction
        return [direction] * len(names), 7

    result = select_power_group(raw, room(*CATALOG), choose, member_batch=members,
                                use_member_direction=True, direction_pair=pair if together else None)
    assert result["inference_ms"] == 12 + (6 if together else 10)
    if verdict == "exact":
        assert result["group"] == "全部边柜灯" and result["members"] == ["0", "3"]
        assert result["action"] == direction
    else:
        assert result["action"] == "clarify" and "members" not in result


@pytest.mark.parametrize("second", [frozenset(), frozenset(CATALOG), frozenset(("投射灯",)), None])
def test_conflicting_or_missing_vote_never_switches_to_an_unmentioned_set(second):
    groups = room_power_groups(room(*CATALOG))
    unused = Mock(side_effect=AssertionError)
    for answers in ((FAMILY, second), (second, FAMILY)):
        assert review_whole_lamp_selection("全部边柜灯", groups, unused,
                                           lambda *args: (answers, 9)) == ("clarify", 9)
    unused.assert_not_called()


@pytest.mark.parametrize(("text", "names", "expected"), [
    ("所有的灯一起打开", CATALOG, "全部灯具"),
    ("把全部边柜灯都开启", ("边柜灯1", "边柜灯2"), "全部灯具"),
    ("所有边柜灯１", CATALOG, "clarify"),
    ("开边柜灯 2", CATALOG, "clarify"),
    ("边柜灯", ("边柜灯1", "边柜灯1", "阅读灯", "吸顶灯"), "clarify"),
    ("边柜灯", ("边柜灯1", "边柜灯2", "吸顶灯"), "clarify"),
    ("边柜灯", ("边柜灯1", "边柜灯2", "甲", "乙", "丙", "丁", "戊", "己", "庚"), "clarify"),
])
def test_numbered_targets_unrepresentable_partitions_and_full_room_do_not_guess(text, names, expected):
    unused = Mock(side_effect=AssertionError)
    assert review_whole_lamp_selection(text, room_power_groups(room(*names)), unused, unused) == (expected, 0)
    unused.assert_not_called()


@pytest.mark.parametrize(("votes", "verdict"), [
    ((frozenset(), frozenset()), "clarify"),
    ((frozenset(("投射灯",)), frozenset(("投射灯",))), "clarify"),
    ((None, None), "clarify"),
    ((frozenset(CATALOG), frozenset(CATALOG)), "全部灯具"),
])
def test_other_consensus_must_not_substitute_an_unmentioned_group(votes, verdict):
    groups = room_power_groups(room(*CATALOG))
    result = review_whole_lamp_selection("全屋都开，包括边柜灯", groups, None, lambda *args: (votes, 8))
    assert result == (verdict, 8)
