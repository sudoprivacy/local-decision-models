"""Request-local batching of the same three default-adapter questions."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from home_decision_provider import Scorer
from home_named_lamp_power import compare_named_candidate
from home_room_brightness import power_on_questions
from home_room_selection import lamp_direction_question

TEXT = "麻烦把阅读灯打开。"


def snapshot():
    lamps = [dict(label=f"灯{i}", display_name=n, product_type=3, online=True, state={"power": False})
             for i, n in enumerate(["阅读灯", "壁灯"], 1)]
    return dict(observed_at="2026-12-19T01:00:00Z", devices=lamps, completed_power_changes=[], latest_change=None,
                brightness_request={"step_pp": 10, "amounts": []})


@pytest.mark.parametrize("vote,power", [("named/off", False), ("named/off", True), ("named/on", True)])
def test_no_open_batch_for_other_goals(vote, power):
    room = snapshot()
    room["devices"][0]["state"]["power"] = power
    vote_members = Mock(return_value=(["turn_" + vote.split("/")[1], "preserve"], 7))
    result, cost = compare_named_candidate(TEXT, room, "operate", vote, vote_members, opening_members=pytest.fail)
    assert result["target"] == "灯1" and cost == 7
    vote_members.assert_called_once()


def setup_scorer(monkeypatch, scores):
    scorer = object.__new__(Scorer)
    scorer.args = SimpleNamespace(batch_named_open=True, batch_kelvin_roles=True, named_lamp_review=True,
                                  score_request_purpose=True, ground_room_panel=True, relation_members=True,
                                  member_adapter=True)
    scorer.engine = SimpleNamespace(model=object())
    scorer.power_veto = object()
    scorer.lamp_task_readouts = object()
    scorer.named_lamp_models = (object(), object())
    monkeypatch.setattr("home_power_veto.capture_one", lambda *_: nullcontext())
    monkeypatch.setattr("home_lamp_layer_review.capture_review", lambda *_: nullcontext())
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *_: "named/on")
    for path in ("home_power_veto.review_power", "home_power_veto.review_single_pause",
                 "home_action_completeness.review_lamp_advice"):
        monkeypatch.setattr(path, lambda plan, *_: plan)
    scorer.choose = Mock(side_effect=[("operate", 12), ("turn_on", 19)])
    scorer.option_scores = Mock(return_value=(scores, 42))
    scorer.option_votes = Mock(return_value=(["only", ("阅读灯",)], 21))
    scorer.kelvin_votes = Mock(return_value=(("power", "power"), 26))
    return scorer


@pytest.mark.parametrize("scores,direction_retry,pair_retry,action", [
    (([.98, .01, .01], [.99, .01], [.01, .99]), False, False, "turn_on"),
    (([.94, .05, .01], [.99, .01], [.01, .99]), True, False, "turn_on"),
    (([.4, .4, .2], [.99, .01], [.01, .99]), True, False, "turn_on"),
    (([.98, .01, .01], [.5, .5], [.01, .99]), False, True, "turn_on"),
    (([.98, .01, .01], [.99, .01], [.52, .48]), False, True, "turn_on"),
    (([.4, .4, .2], [.5, .5], [.01, .99]), True, True, "turn_on"),
    (([.98, .01, .01], [.99, .01], [.99, .01]), False, False, "clarify"),
])
def test_reuse_only_confident_votes_and_charge_each_call_once(monkeypatch, scores, direction_retry,
                                                              pair_retry, action):
    scorer = setup_scorer(monkeypatch, scores)
    result = scorer.observed_room(TEXT, snapshot())
    assert result["action"] == action and result["executed"] is False
    assert result["inference_ms"] == 12 + 21 + 42 + 19 * direction_retry + 26 * pair_retry
    assert scorer.choose.call_count == 1 + direction_retry
    scorer.option_scores.assert_called_once_with((lamp_direction_question(TEXT), *power_on_questions(TEXT)),
                                                "default")
    assert scorer.kelvin_votes.call_count == pair_retry
    if pair_retry:
        scorer.kelvin_votes.assert_called_once_with(*power_on_questions(TEXT))


def test_no_cross_turn_reuse_or_suppression_of_final_veto(monkeypatch):
    scores = ([.98, .01, .01], [.99, .01], [.01, .99])
    scorer = setup_scorer(monkeypatch, scores)
    veto = Mock(side_effect=lambda plan, *_: {**plan, "action": "clarify"})
    monkeypatch.setattr("home_action_completeness.review_lamp_advice", veto)
    assert scorer.observed_room(TEXT, snapshot())["action"] == "clarify"
    veto.assert_called_once()
    scorer.args.batch_named_open = False
    scorer.choose.side_effect = [("operate", 9), ("turn_on", 11)]
    result = scorer.observed_room(TEXT, snapshot())
    assert result["action"] == "clarify" and result["inference_ms"] == 9 + 21 + 11 + 26
    scorer.option_scores.assert_called_once()
    scorer.kelvin_votes.assert_called_once_with(*power_on_questions(TEXT))


@pytest.mark.parametrize("opening", [True, False])
@pytest.mark.parametrize("tied", [False, True])
def test_joint_votes_reach_the_original_reviews_without_double_charging(monkeypatch, opening, tied):
    scorer = setup_scorer(monkeypatch, None)
    scorer.args.joint_named_power = True
    scorer.engine.template = SimpleNamespace(truncation_strategy="left")
    scorer.room_adapters = Mock()
    del scorer.option_scores, scorer.option_votes
    room = snapshot()
    room["devices"][0]["state"]["power"] = not opening
    direction = "turn_on" if opening else "turn_off"
    text = TEXT if opening else "麻烦把阅读灯关了。"
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *_: "named/on" if opening else "named/off")
    monkeypatch.setattr("home_target_score.option_probabilities", lambda x: x)
    monkeypatch.setattr("home_target_score.score_option_rows", pytest.fail)
    calls = []

    def together(engine, adapters, first, second, score):
        assert engine.template.truncation_strategy == "raise"
        assert len(first) == 2 and len(second) == (3 if opening else 1)
        assert second[0][0] == lamp_direction_question(text, named=True)[0]
        assert second[0][1]["options"] == list(lamp_direction_question(text, named=True)[2].values())
        calls.append(len(second))
        n = len(first[1][1]["options"])
        scope = [[0, 1, 0, 0], [1] + [0] * (n-1)]
        votes = [[.5, .5, 0] if tied else [int(opening), int(not opening), 0]]
        if opening:
            votes.extend([[.99, .01], [.01, .99]])
        return scope, votes, 53

    monkeypatch.setattr("home_joint_ballot.score_pair", together)
    result = scorer.observed_room(text, room)
    assert calls == [3 if opening else 1]
    assert result["action"] == ("clarify" if tied and not opening else direction)
    assert result["inference_ms"] == 12 + 53 + (19 if tied and opening else 0)
    assert result["executed"] is False
    assert scorer.engine.template.truncation_strategy == "left"
    assert scorer.choose.call_count == (2 if opening and tied else 1)
    scorer.kelvin_votes.assert_not_called()


def test_invalid_score_does_not_trigger_a_silent_retry(monkeypatch):
    scorer = setup_scorer(monkeypatch, ([.98, .01, .01], [.99, .01], [float("nan"), .01]))
    with pytest.raises(ValueError, match="invalid scores"):
        scorer.observed_room(TEXT, snapshot())
    scorer.kelvin_votes.assert_not_called()


@pytest.mark.parametrize("same_inventory", [True, False])
def test_fallback_can_reuse_exact_member_vote_but_must_repeat_direction_and_confirmations(
    monkeypatch, same_inventory
):
    scores = ([.98, .01, .01], [.99, .01], [.01, .99])
    scorer = setup_scorer(monkeypatch, scores)
    # The member selection disagrees with the named proposal. The general
    # selector must still do its own work on the actual chosen target.
    scorer.option_votes.side_effect = lambda *_: (iter(["only", ("壁灯",)]), 21)

    def fallback(raw, _room, _choose, **opts):
        names = ["阅读灯", "壁灯"] if same_inventory else ["壁灯", "阅读灯"]
        votes, cost = opts["member_batch"](raw, names)
        assert votes[names.index("壁灯")] == "turn_on"
        assert cost == 19 + (0 if same_inventory else 21)
        return dict(target="灯2", action="turn_on", inference_ms=cost)

    monkeypatch.setattr("home_room_request_purpose.select_room_action", fallback)
    result = scorer.observed_room(TEXT, snapshot())
    assert result["inference_ms"] == 12 + 21 + 42 + 19 + 26 + (0 if same_inventory else 21)
    assert scorer.option_votes.call_count == (1 if same_inventory else 2)
    assert scorer.choose.call_count == 2
    scorer.kelvin_votes.assert_called_once_with(*power_on_questions(TEXT))
