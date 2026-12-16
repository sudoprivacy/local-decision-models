"""Scene safety at the real provider boundary with deterministic model responses."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
from home_room_request_purpose import scene_command_review

TITLE = "清晨起床"
DETAIL = {"id": "local", "name": TITLE, "description": "点亮床头灯"}
CATALOG = {"revision": "b" * 64, "scenes": [DETAIL]}
RAW = "执行清晨起床"


def stub(*responses):
    obj = object.__new__(hp.Scorer)
    obj.args = SimpleNamespace(scene_intent_adapter="intent", purpose_adapter="purpose")
    answers = iter(responses)
    obj.purpose = ["operate", "direct"]

    def vote(specs, role):
        if role == "purpose":
            assert len(specs) == 2
            return iter(obj.purpose), 15
        return iter(next(answers)), 10

    obj.option_votes = Mock(side_effect=vote)
    return obj


def tied():
    yield "direct"
    raise hp.TiedDecision(0)


def test_name_candidates_retain_complete_utterance_and_longer_titles():
    text = "请运行清晨起床二号"
    questions = scene_command_review(text, TITLE)
    assert all(text in state.values() for state, _, _ in questions)
    assert {TITLE, TITLE + "二", TITLE + "二号", "运行" + TITLE, None} <= questions[1][2].keys()


@pytest.mark.parametrize("raw", ["执行起床", "清晨起床，清晨起床", "执行不存在的场景"])
def test_unconfirmed_name_cannot_be_created_by_the_review(raw):
    obj = stub([True], ["local"])
    result = obj.registered_scene(raw, CATALOG)
    assert result["action"] == "clarify_scene" and result["scene_id"] is None
    assert result["executed"] is False and result["inference_ms"] == 20


@pytest.mark.parametrize("responses, action, index", [
    (([False],), "delegate", None), (([True], [None], ["devices"]), "delegate", None),
    (([True], [None], ["scene"]), "clarify_scene", None),
    (([True], ["local"], ["relate", TITLE, "run"]), "clarify_scene", None),
    (([True], ["local"], ["direct", TITLE + "二", "run"]), "clarify_scene", None),
    (([True], ["local"], ["direct", TITLE, "other"]), "clarify_scene", None),
    (([True], ["local"], ["other", TITLE, "run"]), "clarify_scene", None),
    (([True], ["local"], ["direct", None, "run"]), "clarify_scene", None),
    (([True], ["local"], ["direct"]), "clarify_scene", None),
    (([True], ["local"], tied()), "clarify_scene", None),
    (([True], ["local"], ["direct", TITLE, "run"]), "run_scene", "local"),
])
def test_review_cannot_change_a_target_or_make_a_passive_request_active(responses, action, index):
    obj = stub(*responses)
    got = obj.registered_scene(RAW, CATALOG)
    assert got["action"] == action and got["scene_id"] == index
    assert got["executed"] is False and got["mode"] == "advice"
    extra = sum(call.args[1] == "purpose" for call in obj.option_votes.call_args_list)
    assert got["inference_ms"] == 10 * len(responses) + 15 * extra
    assert obj.option_votes.call_count == len(responses) + extra


def test_catalog_name_alone_still_goes_through_the_existing_name_only_contract():
    obj = stub([True], ["local"])
    got = obj.registered_scene(TITLE, CATALOG)
    assert got["action"] == "run_scene" and got["scene_id"] == "local"
    assert got["executed"] is False and got["inference_ms"] == 20
    assert obj.option_votes.call_count == 2


def test_booking_is_preserved_while_indirect_requests_stay_out():
    raw = "明天六点运行清晨起床"
    obj = stub([True], ["local"], ["other", TITLE, "other"])
    obj.purpose = ["rule", "direct"]
    result = obj.registered_scene(raw, CATALOG)
    assert result["scene_id"] == "local" and result["executed"] is False
    assert result["inference_ms"] == 45
    pair, role = obj.option_votes.call_args.args
    assert role == "purpose" and pair[0][0]["员工原话"] == raw and pair[1][0]["用户原话"] == raw
    obj = stub([True], ["local"], ["relate", TITLE, "run"])
    obj.purpose = ["rule", "relate"]
    assert obj.registered_scene("她说" + raw, CATALOG)["scene_id"] is None
    assert obj.option_votes.call_count == 4


def test_room_review_veto_cannot_fall_back_to_device_controls():
    obj = stub([True], ["local"], ["relate", TITLE, "run"])
    got = obj.room_with_scenes("他说" + RAW, {"room": {"observed_at": "t"}, "scene_catalog": CATALOG})
    assert got["action"] == "clarify_scene" and got["target"] == "clarify"
    assert got["observed_at"] == "t" and got["executed"] is False

@pytest.mark.parametrize("tail, vote, expected", [
    ("吧", "plain", "run_scene"), ("增强版", "changed", "clarify_scene"),
    ("二号", None, "clarify_scene"), ("吧", "changed", "clarify_scene"),
])
def test_suffix_is_decided_by_model_with_the_complete_input(tail, vote, expected):
    obj = stub([True], ["local"], ["direct", TITLE, "run", vote])
    got = obj.registered_scene(RAW + tail, CATALOG)
    assert got["action"] == expected and got["executed"] is False
    checks, role = obj.option_votes.call_args_list[2].args
    assert role == "default" and len(checks) == 4
    assert checks[-1][0] == {"整句": RAW + tail, "原名": TITLE, "原名后面的原文": tail}


@pytest.mark.parametrize("purpose", ["operate", "undo_named", "undo_latest", "hold"])
def test_purpose_cannot_override_a_rejected_immediate_command(purpose):
    obj = stub([True], ["local"], ["relate", TITLE, "run"])
    obj.purpose = [purpose, "direct"]
    result = obj.registered_scene("她说" + RAW, CATALOG)
    assert result["action"] == "clarify_scene" and result["scene_id"] is None


def test_secondary_vote_tie_fails_closed():
    obj = stub([True], ["local"], ["other", TITLE, "other"])
    obj.purpose = tied()
    result = obj.registered_scene("她说" + RAW, CATALOG)
    assert result["action"] == "clarify_scene" and result["inference_ms"] == 45


def test_unregistered_title_cannot_be_restored_by_booking_vote():
    obj = stub([True], ["local"], ["direct", TITLE + "2", "other", "changed"])
    obj.purpose = ["rule", "direct"]
    assert obj.registered_scene("明天" + RAW + "2", CATALOG)["action"] == "clarify_scene"
