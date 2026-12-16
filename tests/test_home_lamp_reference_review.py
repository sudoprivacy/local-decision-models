"""Exercise the optional review after the original room plan, with no device transport."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
from home_room_selection import lamp_number_conflicts, lamp_reference_review

LAMPS = [
    {"label": "a", "display_name": "走廊灯1", "product_type": 3},
    {"label": "b", "display_name": "走廊灯2", "product_type": 3},
    {"label": "c", "display_name": "台灯", "product_type": 3, "demo_lamp": True},
]
ROOM = {"devices": LAMPS + [{"label": "panel", "product_type": 13}]}
TEXT = "  同事说把一号走廊灯关了？  "
ADVICE = {"mode": "advice", "model": hp.MODEL, "observed_at": "2026-01-01T00:00:00Z",
          "executed": False, "target": "a", "action": "turn_off", "inference_ms": 11}
PAIR = {**ADVICE, "target": "group", "members": ["a", "b"], "group": "sample"}


def run(advice, answers, room=ROOM):
    scorer = object.__new__(hp.Scorer)
    scorer.option_votes = Mock(return_value=(answers, 19))
    original = advice.copy()
    result = scorer.review_lamp_reference(TEXT, room, advice)
    assert advice == original
    if scorer.option_votes.called:
        scorer.option_votes.assert_called_once()
        questions, role = scorer.option_votes.call_args.args
        assert role == "purpose" and all(TEXT in row.values() for row, _, _ in questions)
    return result, scorer.option_votes.called


def test_aliases_come_from_the_registered_names_only():
    questions = lamp_reference_review(TEXT, LAMPS)
    assert questions[1][0]["登记灯名与别名"] == ["走廊灯1（一号走廊灯、走廊灯一）", "走廊灯2（二号走廊灯、走廊灯二）",
                                         "台灯（办公室演示灯）"]
    assert list(questions[1][2]) == ["a", "b", "c", False, None]
    more = [{**LAMPS[0], "display_name": "走廊灯12"}]
    assert lamp_reference_review(TEXT, more)[1][0]["登记灯名与别名"] == ["走廊灯12"]


@pytest.mark.parametrize("advice,answers", [
    (ADVICE, ["direct", "a", "direct"]),
    (PAIR, ["direct", False, "direct"]),
    (PAIR, ["relate", "c", "direct"]),  # exclusions can name the preserved lamp
    ({**ADVICE, "action": "read"}, ["a"]),
])
def test_consistent_result_only_adds_elapsed_time(advice, answers):
    result, called = run(advice, answers)
    assert called and result == {**advice, "inference_ms": 30}


def tied():
    yield "direct"
    raise hp.TiedDecision(0)


@pytest.mark.parametrize("advice,answers", [
    (ADVICE, ["relate", "a", "direct"]),
    (ADVICE, ["other", "a", "direct"]),
    (ADVICE, ["direct", "a", "relate"]),
    (ADVICE, ["direct", "b", "direct"]),
    (ADVICE, ["direct", False, "direct"]),
    (ADVICE, ["direct", None, "direct"]),
    (ADVICE, tied()),
    (PAIR, ["direct", "b", "direct"]),
    (PAIR, ["direct", None, "direct"]),
    (PAIR, ["direct", False, "relate"]),
    ({**ADVICE, "action": "keep"}, ["direct", "b", "direct"]),
    ({**ADVICE, "action": "read"}, [None]),
])
def test_conflict_drops_the_entire_plan(advice, answers):
    result, called = run(advice, answers)
    assert called and result == {**ADVICE, "action": "clarify", "target": None, "inference_ms": 30}


@pytest.mark.parametrize("name", ["走廊灯一", "一号走廊灯", "走廊灯1", "办公室演示灯"])
def test_ambiguous_alias_abstains_without_scoring(name):
    room = {"devices": [*LAMPS, {**LAMPS[0], "label": "d", "display_name": name}]}
    result, called = run(PAIR, [], room)
    assert not called and result == {**ADVICE, "target": None, "action": "clarify"}


@pytest.mark.parametrize("changes", [{"action": "hold"}, {"action": "clarify"}, {"target": "panel"},
                                    {"action": "run_scene"}, {"action": "brighten"}])
def test_no_promotion_or_unrelated_checks(changes):
    advice = {**ADVICE, **changes}
    result, called = run(advice, [])
    assert not called and result is advice


@pytest.mark.parametrize("raw,conflict", [
    ("十一号走廊灯呢", True), ("走廊灯十一亮不亮", True), ("走廊灯12亮没亮", True),
    ("二号走廊灯的读数", True), ("走廊灯一怎么样", False), ("1号走廊灯的状态", False),
    ("昨天十一点走廊灯1开着吗", False), ("那盏灯呢", False),
])
def test_numeric_check_only_uses_complete_adjacent_identifiers(raw, conflict):
    assert lamp_number_conflicts(raw, LAMPS, "a") is conflict


def test_read_review_cannot_rescue_or_substitute_an_identifier():
    scorer = object.__new__(hp.Scorer)
    scorer.option_votes = Mock(return_value=(["a"], 21))
    advice = {**ADVICE, "action": "read"}
    result = scorer.review_lamp_reference("走廊灯十一现在亮吗", ROOM, advice)
    assert result["action"] == "clarify" and result["target"] is None
    questions, role = scorer.option_votes.call_args.args
    assert len(questions) == 1 and questions[0][0]["员工原话"] == "走廊灯十一现在亮吗"
    assert role == "purpose"
    scorer.option_votes.return_value = ([None], 17)
    result = scorer.review_lamp_reference("一号走廊灯状态", ROOM, advice)
    assert result["action"] == "clarify" and result["target"] is None


@pytest.mark.parametrize("enabled,prior,expected,called", [
    (False, "turn_off", "turn_off", False),
    (True, "hold", "hold", False),
    (True, "turn_off", "clarify", True),
])
def test_provider_keeps_prior_veto_and_respects_flag(monkeypatch, enabled, prior, expected, called):
    import home_power_veto
    import home_room_request_purpose

    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, review_lamp_reference=enabled)
    scorer.power_veto = object()
    scorer.option_votes = Mock(return_value=(["relate", "a", "relate"], 19))
    selection = Mock(return_value={"target": "a", "action": "turn_off", "inference_ms": 11})
    monkeypatch.setattr(home_room_request_purpose, "select_purpose_action", selection)
    monkeypatch.setattr(home_power_veto, "review_power", lambda plan, *_: {**plan, "action": prior})
    result = scorer.observed_room(TEXT, {**ROOM, "observed_at": ADVICE["observed_at"],
                                         "completed_power_changes": [], "latest_change": None})
    assert selection.call_args.args[0] == TEXT
    assert result["action"] == expected and result["executed"] is False
    assert result["inference_ms"] == (30 if called else 11)
    assert scorer.option_votes.called == called
