"""Exercise the complete exclusion path without an executor or a device connection."""

from collections import Counter
from itertools import permutations

import pytest
from home_decision_worker import review_flags
from home_lamp_exclusion_cases import cases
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


@pytest.mark.parametrize("order", tuple(permutations(NAMES)))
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


@pytest.mark.parametrize("order", tuple(permutations(NAMES)))
def test_singleton_requires_full_agreement_and_keeps_original_checks(monkeypatch, order):
    room, choose, options, calls = route(named=True, excluded=NAMES[1:], order=order)
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *_: "rest/off")
    check = NamedLampReview(RAW, room, None, None, review_exclusion=True)

    def original(text, inventory, chooser, **flags):
        assert text == RAW and inventory is room and chooser is choose and options == flags
        calls.append("original")
        return {"target": "id" + NAMES[0], "action": "turn_off", "inference_ms": 31}

    result = check.select(original, RAW, room, choose, **options)
    assert calls == ["class", "members", "verify", "original"]
    assert result == {"target": "id" + NAMES[0], "action": "turn_off", "inference_ms": 64}
    assert not check.agreed and check.expected is None


@pytest.mark.parametrize("overrides", [
    {"action": "keep"}, {"action": "turn_on"}, {"target": "id" + NAMES[1]},
    {"target": "group", "members": ["id" + NAMES[0]]}, {"members": []}, {"room_contact": {}},
])
def test_member_vote_alone_cannot_rewrite_a_single(overrides):
    room, choose, options, calls = route(named=True, excluded=NAMES[1:])
    prior = {"target": "id" + NAMES[0], "action": "turn_off", "inference_ms": 30, **overrides}
    result = review_excluded_lamp(RAW, room, "rest/off", choose, options, verify_single=lambda: prior)
    assert calls == ["class", "members", "verify"]
    assert result == {"target": "clarify", "action": "clarify", "inference_ms": 63}


@pytest.mark.parametrize("args", [
    {"excluded": NAMES[1:], "response": "different"},
    {"excluded": NAMES[1:], "direction": "turn_on"},
    {"excluded": NAMES[:2] + NAMES[3:]},
])
def test_no_second_opinion_on_rejected_or_unrelated_singleton(args):
    room, choose, options, calls = route(named=True, **args)
    result = review_excluded_lamp(RAW, room, "rest/off", choose, options,
                                  verify_single=lambda: pytest.fail("invalid recheck"))
    assert result["action"] == "clarify" and calls == ["class", "members", "verify"]


def test_synthetic_cases_balance_both_directions_and_keep_opposite_requests_separate():
    rows = cases(NAMES)
    assert len(rows) == len({row[1] for row in rows}) == 144
    for idx, name in enumerate(NAMES):
        for power in (0, 1):
            block = [(kind, text, key) for kind, text, k, state, key in rows if (k, state) == (idx, power)]
            assert [key for _, _, key in block] == list(range(18))
            assert all(name in text for _, text, _ in block)
            assert Counter(kind for kind, _, _ in block) == {
                "except": 5, "now": 3, "pair": 2, "group": 2, "opposite": 1, "mixed": 1,
                "later": 1, "guide": 1, "cancel": 1, "reported": 1,
            }
            for kind, text, _ in block:
                if kind == "pair":
                    assert NAMES[(idx + 1) % 4] in text
                if kind == "opposite":
                    assert "打开" in text and "关闭" in text


@pytest.mark.parametrize("invalid", [NAMES[:3], NAMES + ("门灯",), ("a", "a", "b", "c"), "abcd", (*NAMES[:3], "")])
def test_synthetic_cases_reject_ambiguous_catalogs(invalid):
    with pytest.raises(ValueError):
        cases(invalid)
