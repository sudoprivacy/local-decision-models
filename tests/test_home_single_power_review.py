from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from home_room_selection import lamp_relation_vote, select_room_action
from home_single_power_review import confirms_power, review, target_name


RAW = "  麻烦开下演示灯  "
ROOM = {"observed_at": "2026-12-14T01:00:00Z", "devices": [
    dict(product_type=3, display_name="筒灯", label="灯甲", online=True, state={"power": False}, demo_lamp=True),
    dict(product_type=3, display_name="射灯", label="灯乙", online=True, state={"power": False}),
]}


@pytest.mark.parametrize("answer,expected", [
    (["turn_on", "exact", "exact"], "turn_on"),
    (["turn_off", "exact", "exact"], "turn_off"),
    (["turn_on", "other", "exact"], "unclear"),
    (["turn_on", "passive", "exact"], "unclear"),
    (["turn_off", "exact", "other"], "unclear"),
    (["unclear", "exact", "exact"], "unclear"),
])
def test_single_lamp_requires_direction_class_and_coverage(answer, expected):
    def batch(specs, role):
        assert role == "default" and len(specs) == 3
        assert all(x[0]["员工原话"] == RAW for x in specs)
        assert specs[0][0]["这一盏灯"] == specs[2][0]["这一盏灯"] == "筒灯（办公室演示灯）"
        return iter(answer), 7

    assert target_name(ROOM["devices"][1]) == "射灯"
    assert review(RAW, target_name(ROOM["devices"][0]), batch) == (expected, 7)


@pytest.mark.parametrize("row", [[], ["turn_on"], ["keep", "exact", "exact"],
                                 ["turn_on", "exact", "exact", "exact"]])
def test_bad_vote_shape_or_action_is_rejected(row):
    with pytest.raises(ValueError):
        review(RAW, "筒灯", Mock(return_value=(iter(row), 5)))


def test_exact_single_target_and_action_only():
    prior = ("灯甲", "turn_on")
    a = dict(target="灯甲", action="turn_on", executed=False, mode="advice")
    assert confirms_power(a, prior)
    assert not confirms_power(a, None)
    for change in [dict(target="灯乙"), dict(action="turn_off"), dict(room_kelvin={}),
                   dict(members=["灯甲"]), dict(same_lamp_open=True)]:
        assert not confirms_power({**a, **change}, prior)


@pytest.mark.parametrize("relation,reference", [("only", ("筒灯",)), ("except", ("射灯",))])
def test_single_review_uses_resolved_member_not_reference(relation, reference):
    batch = Mock(return_value=(iter([relation, reference]), 2))
    single = Mock(return_value=("turn_on", 7))
    choose = Mock(side_effect=AssertionError)
    result = lamp_relation_vote(RAW, ["筒灯", "射灯"], batch, choose, demo_name="筒灯", review_single=single)
    assert result == (["turn_on", "preserve"], 9)
    single.assert_called_once_with(RAW, "筒灯")


def test_pair_ends_before_membership_check():
    events = []

    @contextmanager
    def pair():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def members(raw, names):
        assert raw == RAW and names == ["筒灯", "射灯"]
        events.append("members")
        return ["turn_on", "preserve"], 5

    def choose(state, question, options):
        assert state["用户原话"] == RAW
        choice = "turn_on" if "选中的设备" in state else "灯甲"
        assert choice in options
        events.append(choice)
        return choice, 3

    reply = select_room_action(RAW, ROOM, choose, include_inventory=False, include_groups=True,
                               room_pair=pair, panel_purpose="operate", use_member_direction=True,
                               group_pair=lambda *_: ((False, "lamp"), 4), member_batch=members)
    assert events == ["enter", "灯甲", "turn_on", "exit", "members"]
    assert reply == {"target": "灯甲", "action": "turn_on", "inference_ms": 15}


def test_exception_releases_pair_and_read_never_enters():
    events = []

    @contextmanager
    def pair():
        try:
            yield
        finally:
            events.append("exit")

    with pytest.raises(RuntimeError):
        select_room_action(RAW, ROOM, Mock(side_effect=RuntimeError), include_inventory=False,
                           panel_purpose="operate", room_pair=pair)
    answer = select_room_action("哪盏灯开着", ROOM, Mock(return_value=("clarify", 1)),
                                include_inventory=False, panel_purpose="read", room_pair=pair)
    assert answer["action"] == "clarify" and events == ["exit"]
