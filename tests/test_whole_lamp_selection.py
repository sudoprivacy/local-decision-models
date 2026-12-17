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
            assert calls == [["narrow", "wide"], ["wide", "narrow"]]
            return verdict, 3
        assert state["同类灯"] == "边柜灯" and state["用甲类代称后的原话"] == "  只处理全部甲类设备  "
        assert set(options) == {"narrow", "wide"}
        calls.append(list(options))
        return "narrow", 5

    def pair(first, second):
        assert first[0]["员工原话"] == second[0]["员工原话"] == raw
        if "lamp" in first[2]:
            return iter(["lamp", direction]), 2
        assert first[:2] == second[:2] and list(first[2]) == list(reversed(second[2]))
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


@pytest.mark.parametrize("second", ["wide", "undecided", None, ""])
def test_conflicting_or_missing_vote_never_switches_to_an_unmentioned_set(second):
    groups = room_power_groups(room(*CATALOG))
    unused = Mock(side_effect=AssertionError)
    for answers in (("narrow", second), (second, "narrow")):
        assert review_whole_lamp_selection("全部边柜灯", groups, unused,
                                           lambda *args: (answers, 9)) == ("clarify", 9)
    unused.assert_not_called()


@pytest.mark.parametrize(("text", "names", "expected"), [
    ("所有的灯一起打开", CATALOG, "全部灯具"),
    ("把全部边柜灯都开启", ("边柜灯1", "边柜灯2"), "全部灯具"),
    ("所有边柜灯１", CATALOG, "clarify"),
    ("开边柜灯 2", CATALOG, "clarify"),
    ("边柜灯", ("边柜灯1", "边柜灯1", "阅读灯", "吸顶灯"), "clarify"),
    ("甲类设备还有边柜灯", ("边柜灯1", "边柜灯2", "吸顶灯"), "clarify"),
    ("边柜 灯", CATALOG, "clarify"),
])
def test_numbered_targets_unrepresentable_partitions_and_full_room_do_not_guess(text, names, expected):
    unused = Mock(side_effect=AssertionError)
    assert review_whole_lamp_selection(text, room_power_groups(room(*names)), unused, unused) == (expected, 0)
    unused.assert_not_called()


@pytest.mark.parametrize(("votes", "verdict"), [
    ((frozenset(), frozenset()), "clarify"),
    ((frozenset(("投射灯",)), frozenset(("投射灯",))), "clarify"),
    ((None, None), "clarify"),
    (("wide", "wide"), "全部灯具"),
])
def test_other_consensus_must_not_substitute_an_unmentioned_group(votes, verdict):
    groups = room_power_groups(room(*CATALOG))
    result = review_whole_lamp_selection("全屋都开，包括边柜灯", groups, None, lambda *args: (votes, 8))
    assert result == (verdict, 8)


@pytest.mark.parametrize("names", [
    ("边柜灯1", "边柜灯2", "吸顶灯"),
    ("边柜灯1", "边柜灯2", "甲", "乙", "丙", "丁", "戊", "己", "庚"),
    ("边柜灯1", "边柜灯2", "灯罩3", "灯罩4"),
])
def test_binary_scope_does_not_depend_on_number_of_other_families(names):
    groups = room_power_groups(room(*names))
    votes = Mock(return_value=(iter(["narrow", "narrow"]), 8))
    assert review_whole_lamp_selection("边柜灯", groups, None, votes) == ("全部边柜灯", 8)
    first, second = votes.call_args.args
    assert len(first[2]) == len(second[2]) == 2
    assert list(first[2]) == list(reversed(second[2]))
    groups["全部边柜灯"] = groups["全部灯具"]
    assert review_whole_lamp_selection("边柜灯", groups, None, votes) == ("clarify", 0)
    votes.assert_called_once()


def test_full_inventory_also_needs_an_exact_vote_after_both_scope_reviews():
    raw = "把所有灯都关掉，边柜灯也包括在内。"
    inventory = room(*CATALOG)
    def choose(state, question, choices):
        assert state["员工原话"] == raw
        if "lamp" in choices:
            return "lamp", 3
        if "wide" in choices:
            return "wide", 5
        assert "exact" in choices and set(state["将被操作的全部设备"]) == set(CATALOG)
        return "different", 7
    actual = select_power_group(raw, inventory, choose, use_member_direction=True,
                                member_batch=lambda *_: (["turn_off"] * 4, 2))
    assert actual["action"] == "clarify" and "members" not in actual
    assert actual["inference_ms"] == 22


@pytest.mark.parametrize(("complement", "answer", "allowed"), [
    (False, ("narrow", "narrow"), True),
    (False, ("wide", "wide"), False),
    (False, ("narrow", "wide"), False),
    (True, ("preserve", "preserve"), True),
    (True, ("include", "include"), False),
    (True, ("preserve", "include"), False),
    (True, ("narrow", "narrow"), False),
])
@pytest.mark.parametrize("operation", ["turn_on", "turn_off"])
def test_partial_review_keeps_the_original_members_or_abstains(complement, answer, allowed, operation):
    raw = "讨论到边柜灯时，保留整句原话"
    request = room(*CATALOG)
    indexes = [1, 2] if complement else [0, 3]
    roles = [operation if i in indexes else "preserve" for i in range(4)]
    events = []

    def pair(first, second):
        if "lamp" in first[2]:
            return iter(["lamp", operation]), 4
        assert events == ["checked"]
        assert first[0]["员工原话"] == second[0]["员工原话"] == raw
        assert first[0]["用甲类代称后的原话"] == raw.replace("边柜灯", "甲类设备")
        assert set(first[2]) == ({"preserve", "include"} if complement else {"narrow", "wide"})
        assert list(first[2]) == list(reversed(second[2]))
        events.append("reviewed")
        return iter(answer), 8

    def verify(state, question, options):
        assert "exact" in options
        assert state["将被操作的全部设备"] == [CATALOG[i] for i in indexes]
        events.append("checked")
        return "exact", 2

    result = select_power_group(raw, request, verify, use_member_direction=True, direction_pair=pair,
                                member_batch=lambda *args, **kwargs: (roles, 5))
    assert events == ["checked", "reviewed"]
    assert result["inference_ms"] == 19
    if allowed:
        assert result["action"] == operation and result["members"] == [str(i) for i in indexes]
    else:
        assert result == {"action": "clarify", "target": "clarify", "inference_ms": 19}


@pytest.mark.parametrize("phrase", [
    "把边柜灯1和边柜灯2都打开",
    "把边柜灯１和边柜灯２都关上",
    "打开投射灯和阅读灯",
])
def test_existing_member_check_handles_explicit_names_without_a_family_review(phrase):
    unused = Mock(side_effect=AssertionError)
    groups = room_power_groups(room(*CATALOG))
    for selection in ("全部边柜灯", "灯具保留：边柜灯"):
        assert review_whole_lamp_selection(phrase, groups, unused, unused, proposal=selection) == (selection, 0)
    unused.assert_not_called()


def test_rejected_member_list_is_never_reconsidered_as_a_different_group():
    def choose(state, question, choices):
        if "lamp" in choices:
            return "lamp", 4
        assert "exact" in choices
        return "different", 2

    actual = select_power_group("把所有灯打开，边柜灯也开", room(*CATALOG), choose,
                                member_batch=lambda *_: (["turn_on", "preserve", "preserve", "turn_on"], 3),
                                use_member_direction=True)
    assert actual == {"action": "clarify", "target": "clarify", "inference_ms": 9}
