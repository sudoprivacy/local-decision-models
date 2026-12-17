from copy import deepcopy

import pytest
from home_lamp_reference_check import review_reference


def example(group=False):
    room = {"observed_at": "sample", "devices": [
        {"label": "甲灯", "product_type": 3, "display_name": "条灯1"},
        {"label": "乙灯", "product_type": 3, "display_name": "条灯2"},
        {"label": "第三台", "product_type": 3, "display_name": "门灯"},
    ]}
    proposal = {"mode": "advice", "model": "home-decision-9b", "action": "turn_on",
                "observed_at": "sample", "executed": False, "target": "甲灯", "inference_ms": 1333}
    if group:
        proposal.update(target="group", members=["甲灯", "乙灯"])
    return room, proposal


def vote(kind, field="power"):
    return kind, field, kind + "/" + field


@pytest.mark.parametrize("text,kind", [
    ("打开靠墙的条灯", "place"), ("条灯都开", "many"), ("开条灯10", "index_conflict"),
    ("打开条灯 ２", "index"), ("给条灯开一下", "name")
])
def test_does_not_guess_or_switch_to_a_different_lamp(text, kind):
    room, proposal = example()
    if kind == "index_conflict":
        room["devices"][1]["display_name"] = "条灯10"
        kind = "index"
    saved = deepcopy(proposal)
    answer = review_reference(text, room, proposal, vote(kind))
    assert proposal == saved and answer == dict(proposal, action="clarify", target=None)


@pytest.mark.parametrize("text,kind", [
    ("条灯１给我开一下", "index"), ("打开第一条条灯", "index"), ("开甲灯", "name"),
    ("条灯 1 开", "name"), ("打开演示灯", "name"),
])
def test_explicit_name_role_or_number_never_changes_membership(text, kind):
    room, proposal = example()
    room["devices"][0]["demo_lamp"] = True
    assert review_reference(text, room, proposal, vote(kind)) is proposal


def test_position_in_registry_and_singleton_light():
    room, proposal = example()
    room["devices"][0]["display_name"] = "左侧条灯"
    assert review_reference("打开左侧条灯", room, proposal, vote("place")) is proposal
    assert review_reference("打开右侧条灯", room, proposal, vote("place"))["action"] == "clarify"
    assert review_reference("打开门灯", room, dict(proposal, target="第三台"), vote("name"))["target"] == "第三台"


def test_drops_partial_color_and_unrelated_group_power_but_preserves_other_requests():
    room, proposal = example()
    proposal.update(action="cooler", room_kelvin={"goal": 4500}, same_lamp_open=True)
    rejected = review_reference("条灯一起调冷", room, proposal, vote("many", "temperature"))
    assert rejected["action"] == "clarify" and rejected["target"] is None
    assert "same_lamp_open" not in rejected and "room_kelvin" not in rejected
    room, group = example(group=True)
    declined = review_reference("所有条灯调亮一点", room, group, vote("many", "level"))
    assert declined["action"] == "clarify" and "members" not in declined and declined["executed"] is False
    assert review_reference("打开所有条灯", room, group, vote("many")) is group
    for action in ("read", "help_request", "future_rule", "review_restore", "open", "keep", "close_contact"):
        prior = dict(group, action=action)
        assert review_reference("原话", room, prior, vote("hold", "hold")) is prior


@pytest.mark.parametrize("update", [
    {"observed_at": "stale"}, {"target": "missing"}, {"mode": "execute"}, {"executed": True},
    {"target": "group", "members": ["甲灯", "甲灯"]}, {"target": "group", "members": ["甲灯"]},
    {"members": ["乙灯"]},
])
def test_rejects_invalid_proposal(update):
    room, proposal = example()
    with pytest.raises(ValueError):
        review_reference("开条灯", room, dict(proposal, **update), vote("name"))


def test_rejects_other_classifier_outputs():
    room, proposal = example()
    with pytest.raises(ValueError):
        review_reference("打开条灯", room, proposal, ("only", "on", "only/on"))
