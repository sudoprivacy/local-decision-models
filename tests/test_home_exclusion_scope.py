"""Exercise the complete exclusion path without an executor or a device connection."""

from itertools import permutations

import pytest
from home_decision_worker import review_flags
from home_named_lamp_power import review_excluded_lamp
from home_named_lamp_review import NamedLampReview

NAMES = ("书柜灯1", "书柜灯12", "壁灯", "工作灯")
RAW = "书柜灯1先别动，其他的灯全关"


def inventory(names=NAMES):
    return {"devices": [dict(product_type=3, state={"power": True}, online=True, label="id" + name,
                             display_name=name) for name in names]}


def route(*, excluded=NAMES[:1], vote="rest/off", order=NAMES, response="exact",
          direction="turn_off", online=True, named=False, device_class="lamp"):
    room = inventory(order)
    room["devices"][1]["online"] = online
    calls = []

    def choose(state, question, options):
        assert state["员工原话"] == RAW
        assert response in options
        calls.append("verify")
        return response, 11

    def classify(first, second):
        assert first[0]["员工原话"] == second[0]["员工原话"] == RAW
        calls.append("class")
        return iter((device_class, direction)), 10

    def members(text, names, *, direction):
        assert text == RAW and tuple(names) == order
        calls.append("members")
        action = direction()
        return ["preserve" if n in excluded else action for n in names], 12

    options = dict(include_groups=True, panel_purpose="operate", member_batch=members,
                   use_member_direction=True, direction_pair=classify)
    if not named:
        return review_excluded_lamp(RAW, room, vote, choose, options), calls
    return room, choose, options, calls


@pytest.mark.parametrize("order", permutations(NAMES))
@pytest.mark.parametrize("power", ("on", "off"))
def test_proposal_comes_from_entire_group_with_explicit_exception(order, power):
    # Synthetic model votes deliberately vary independently of the surface verb.
    result, calls = route(order=order, vote="rest/" + power, direction="turn_" + power)
    assert calls == ["class", "members", "verify"]
    assert result["members"] == ["id" + n for n in order if n != NAMES[0]]
    assert result["action"] == "turn_" + power
    assert result["target"] == "group" and result["inference_ms"] == 33


@pytest.mark.parametrize("options", [
    {"response": "different"}, {"online": False}, {"direction": "turn_on"},
    {"excluded": NAMES[1:2]}, {"excluded": NAMES[:2]}, {"excluded": ()},
    {"device_class": "other"}, {"direction": "unclear"},
])
def test_conflict_is_not_repaired_or_retried_on_a_single_light(monkeypatch, options):
    room, choose, flags, calls = route(named=True, **options)
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *_: "rest/off")
    check = NamedLampReview(RAW, room, None, None, review_exclusion=True)
    result = check.select(lambda *_: pytest.fail("unexpected retry"), RAW, room, choose, **flags)
    assert result["action"] == "clarify" and "members" not in result
    assert not check.agreed and check.expected is None
    assert calls.count("members") <= 1


@pytest.mark.parametrize("vote", [None, "hold/hold", "room/off", "named/on", "unexpected"])
def test_other_votes_do_not_activate_exclusion(vote):
    assert route(vote=vote) == (None, [])


@pytest.mark.parametrize("field,value", [
    ("include_groups", False), ("panel_purpose", "read"), ("use_member_direction", False),
    ("member_batch", None), ("direction_pair", None),
])
def test_no_route_without_required_advice_context(field, value):
    room, choose, options, calls = route(named=True)
    options[field] = value
    assert review_excluded_lamp(RAW, room, "rest/on", choose, options) is None
    assert calls == []


def test_unresolved_or_multiple_names_do_not_trigger_candidate():
    room, choose, options, calls = route(named=True)
    for text in ("只开别的灯", "别动书柜灯1和壁灯，开其余的灯", "书柜灯123以外的全开"):
        assert review_excluded_lamp(text, room, "rest/on", choose, options) is None
    assert calls == []


def test_default_off_and_config_requires_attribution_and_joint_model_paths(monkeypatch):
    room, choose, options, calls = route(named=True)
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *_: "rest/off")
    check = NamedLampReview(RAW, room, None, None)
    result = check.select(lambda *a, **kw: {"action": "keep", "inference_ms": 1}, RAW, room, choose, **options)
    assert result == {"action": "keep", "inference_ms": 1} and not calls
    assert review_flags({}) == []
    for missing in ("batch_group_direction", "lamp_attribution", "joint_scene_purpose"):
        cfg = dict(room_history_package=True, batch_group_direction=True, lamp_attribution=True,
                   joint_scene_purpose=True, review_lamp_exclusion=True, joint_named_power=True,
                   scene_intent_adapter=True, curtain_adapter=True, power_review=True, batch_named_open=True,
                   batch_kelvin_roles=True, named_lamp_review=True)
        assert "--review-lamp-exclusion" in review_flags(cfg)
        cfg.pop(missing)
        with pytest.raises(ValueError):
            review_flags(cfg)
