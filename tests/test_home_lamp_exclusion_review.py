"""Reconstruct lamp exclusions in a second model pass without any transport."""

import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_room_selection as hrs

NAMES = ["书灯", "壁灯1", "壁灯2", "地灯"]
RAW = "  除了书灯和壁灯1以外，别的灯都打开  "
ROOM = {"devices": [{"label": label, "display_name": name, "product_type": 3}
                    for label, name in zip("ABCD", NAMES, strict=True)]}
PAIR = frozenset(NAMES[:2])
GOOD = ["turn_on", PAIR, "except"]


def classify(answers=GOOD):
    choose = Mock(side_effect=AssertionError("do not ask for a second direction"))
    review = Mock(return_value=(iter(answers), 17))
    primary = Mock(return_value=(iter(["except", tuple(sorted(PAIR))]), 3))
    result, cost = hrs.lamp_relation_vote(RAW, NAMES, primary, choose, review_exclusion=review)
    assert cost == 20
    primary.assert_called_once()
    review.assert_called_once()
    specs, = review.call_args.args
    assert all(RAW in state.values() for state, _, _ in specs)
    assert specs == hrs.exclusion_questions(RAW, NAMES)
    assert all("保持" not in state for state, _, _ in specs)
    assert len(specs[1][2]) == 7 and None in specs[1][2]
    assert all(sum(name in pair for pair in specs[1][2] if pair) == 3 for name in NAMES)
    return result


def test_review_returns_a_bound_complement():
    proposal = classify()
    assert list(proposal) == ["preserve", "preserve", "turn_on", "turn_on"]
    assert proposal.matches(RAW, NAMES, NAMES[2:], "turn_on")
    assert not proposal.matches(RAW, NAMES[::-1], NAMES[2:], "turn_on")
    assert not proposal.matches(RAW.strip(), NAMES, NAMES[2:], "turn_on")
    assert not proposal.matches(RAW, NAMES, NAMES[:2], "turn_on")
    assert not proposal.matches(RAW, NAMES, NAMES[2:], "turn_off")


@pytest.mark.parametrize("answers", [
    ["turn_on", None, "except"],
    ["turn_on", frozenset(NAMES[-2:]), "except"],
    ["turn_on", frozenset(NAMES[1:3]), "except"],
    ["other", PAIR, "except"],
    ["turn_on", PAIR, "only"],
    ["turn_on", PAIR, "other"],
])
def test_disagreement_does_not_offer_a_partial_replacement(answers):
    assert classify(answers) == ["unclear"] * len(NAMES)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("change", ["same", "text", "order", "opposite"])
def test_group_and_single_reroute_use_the_same_frozen_proof(single, change):
    result = classify()
    if change == "text":
        result = replace(result, text=RAW.strip())
    if change == "order":
        result = replace(result, names=result.names[::-1])
    if change == "opposite":
        result = replace(result, reserved=frozenset(NAMES[-2:]), text="另一次请求")
    votes = Mock(return_value=(result, 20))
    choose = Mock(return_value=("lamp", 5))
    if single:
        plan = hrs.verify_single_lamp_scope(RAW, ROOM, choose, votes, "C", "turn_on", 9)
    else:
        plan = hrs.select_power_group(RAW, ROOM, choose, member_batch=votes, use_member_direction=True)
    votes.assert_called_once_with(RAW, NAMES)
    choose.assert_called_once()
    if change == "same":
        assert plan["action"] == "turn_on" and plan["members"] == ["C", "D"]
        assert plan["inference_ms"] == (34 if single else 25)
    else:
        assert plan["action"] == "clarify" and "members" not in plan


@pytest.mark.parametrize("relation,ref", [("except", (NAMES[0],)), ("only", tuple(sorted(PAIR))), ("all", ())])
def test_other_relations_keep_the_original_direction_and_review(relation, ref):
    check = Mock(side_effect=AssertionError("not a pair of reserved lamps"))
    batch = Mock(return_value=([relation, ref], 3))
    direction = Mock(return_value=("turn_off", 4))
    result, cost = hrs.lamp_relation_vote(RAW, NAMES, batch, direction, review_exclusion=check)
    assert not isinstance(result, hrs.ReviewedExclusion) and cost == 7
    direction.assert_called_once()
    check.assert_not_called()


def test_catalog_limits_before_asking_for_a_pair():
    for names in (NAMES * 2, ["灯" + str(k) for k in range(7)]):
        with pytest.raises(ValueError):
            hrs.exclusion_questions(RAW, names)


@pytest.mark.parametrize("device_class", ["lamp", "panel", "relay", "other"])
@pytest.mark.parametrize("verified", [True, False])
def test_scope_vote_alone_never_implies_a_lamp_or_contact_write(device_class, verified):
    room = {"observed_at": "2026-01-02T03:04:05+00:00",
            "devices": [dict(d, online=True, state={"power": False}) for d in ROOM["devices"]]}
    room["devices"].extend({"label": f"contact-{i}", "product_type": 7, "online": True,
                            "state": {"channel_power": {"1": True}}} for i in range(2))
    selected = classify()
    member_batch = Mock(return_value=(selected if verified else list(selected), 20))
    calls = []

    def choose(state, question, options):
        assert RAW in state.values()
        calls.append(tuple(options))
        if len(calls) == 1:
            assert list(options) == [True, False, "except"]
            return "except", 7
        assert len(calls) == 2 and device_class in options
        return device_class, 11

    plan = hrs.select_room_action(RAW, room, choose, include_groups=True, include_inventory=False,
                                  member_batch=member_batch, use_member_direction=True,
                                  panel_purpose="operate", route_lamp_exclusion=True)
    if device_class == "lamp":
        member_batch.assert_called_once_with(RAW, NAMES)
    else:
        member_batch.assert_not_called()
    if verified and device_class == "lamp":
        assert plan["members"] == ["C", "D"] and plan["action"] == "turn_on"
        assert plan["inference_ms"] == 38
    else:
        assert plan["action"] == "clarify" and "members" not in plan


def test_original_scope_options_remain_unchanged_without_opt_in():
    state, question, choices = hrs.group_scope_question(RAW, False)
    assert list(choices) == [True, False]
    new_state, new_question, expanded = hrs.group_scope_question(RAW, False, offer_exclusion=True)
    assert new_state == state and new_question == question
    assert {k: expanded[k] for k in choices} == choices
