"""No device or scheduler calls. Test the boundary between purpose and name votes."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
from home_room_request_purpose import ground_scene_selection, scene_name_questions

SCENE = {"id": "scene-two", "name": "午后阅读", "description": "打开阅读灯"}
OTHER = {"id": "scene-one", "name": "茶室待客", "description": "调暗茶室的灯"}
CATALOG = {"revision": "c" * 64, "scenes": [OTHER, SCENE]}
RAW = "帮我启动一下午后阅读吧"
POSITIVE = [1, "yes", "午后阅读", "exact", 1]


def scorer(*answers, enabled=True):
    model = object.__new__(hp.Scorer)
    model.args = SimpleNamespace(ground_scene_name=enabled, scene_intent_adapter="test", purpose_adapter="test")
    model.option_votes = Mock(side_effect=[(iter(answer), i) for i, answer in enumerate(answers, 1)])
    return model


def tie():
    raise hp.TiedDecision(0)
    yield


def test_verbatim_candidates_preserve_raw_input_number_and_catalog_order():
    raw = "执行午后阅读二号"
    index, specs = scene_name_questions(raw, CATALOG["scenes"])
    assert index == 1
    assert len(specs) == 5
    for state, _, _ in specs:
        assert raw in state.values()
    assert specs[0][2][1] == SCENE["name"]
    assert {"午后阅读", "午后阅读二", "午后阅读二号", "执行午后阅读", None} <= specs[2][2].keys()


@pytest.mark.parametrize("raw", ["启动茶室", "启动未登记的场景", "午后阅读和茶室待客都执行",
                                  "午后阅读，午后阅读", ""])
def test_missing_repeated_or_ambiguous_name_cannot_promote_a_request(raw):
    check = Mock()
    assert ground_scene_selection(raw, CATALOG["scenes"], "run_scene", SCENE["id"], check) == (
        "clarify_scene", None, 0)
    check.assert_not_called()


def test_overlapping_name_is_not_guessed_even_if_model_selected_one():
    extended = {**SCENE, "id": "new", "name": SCENE["name"] + "二号"}
    assert scene_name_questions("运行午后阅读二号", [SCENE, extended]) is None


@pytest.mark.parametrize("index,value", [(0, 0), (1, "text"), (1, "modify"), (1, "query"), (1, "none"),
                                         (2, "午后阅读二号"), (2, None), (3, "other"), (4, 0), (4, -1)])
def test_any_disagreement_rejects_existing_prediction(index, value):
    votes = POSITIVE.copy()
    votes[index] = value
    model = scorer([True], [SCENE["id"]], votes)
    result = model.registered_scene(RAW, CATALOG)
    assert (result["action"], result["scene_id"], result["inference_ms"]) == ("clarify_scene", None, 6)
    assert not result["executed"]


@pytest.mark.parametrize("purpose", ["operate", "rule", "hold", "read", "help", "text", "undo_latest", "undo_named"])
def test_recovery_needs_an_independent_immediate_purpose(purpose):
    model = scorer([True], [None], ["scene"], [*POSITIVE, purpose])
    result = model.registered_scene(RAW, CATALOG)
    assert result["scene_id"] == (SCENE["id"] if purpose == "operate" else None)
    assert result["action"] == ("run_scene" if purpose == "operate" else "clarify_scene")
    assert result["executed"] is False and result["mode"] == "advice"
    assert result["inference_ms"] == 10
    args, role = model.option_votes.call_args.args
    assert len(args) == 6 and role == "purpose"
    assert args[-1][0]["员工原话"] == RAW


@pytest.mark.parametrize("answers,action", [
    (([False],), "delegate"), ((tie(),), "clarify_scene"),
    (([True], tie(), ["scene"]), "clarify_scene"),
    (([True], [None], tie()), "clarify_scene"),
    (([True], [None], ["devices"]), "delegate"),
    (([True], [OTHER["id"]]), "clarify_scene"),
    (([True], [SCENE["id"]], tie()), "clarify_scene"),
    (([True], [SCENE["id"]], POSITIVE[:-1]), "clarify_scene"),
])
def test_conflicts_cannot_be_rescued_and_tied_votes_still_count_time(answers, action):
    model = scorer(*answers)
    result = model.registered_scene(RAW, CATALOG)
    assert result["action"] == action
    assert result["scene_id"] is None and result["executed"] is False
    assert result["inference_ms"] == sum(range(1, len(answers) + 1))
    assert model.option_votes.call_count == len(answers)


def test_disabled_matches_existing_name_vote_and_bare_name_keeps_separate_review():
    for raw, enabled in ((RAW, False), (SCENE["name"], True)):
        model = scorer([True], [SCENE["id"]], enabled=enabled)
        result = model.registered_scene(raw, CATALOG)
        assert result["action"] == "run_scene" and result["scene_id"] == SCENE["id"]
        assert result["inference_ms"] == 3 and result["executed"] is False
        assert model.option_votes.call_count == 2


def test_speaker_questions_see_complete_turns_and_no_label():
    from home_scene_speaker_probe import speaker_contrasts, speaker_questions

    name = OTHER["name"]
    rows = list(speaker_contrasts(name))
    assert len({raw for _, raw in rows}) == 22 and sum(is_direct for is_direct, _ in rows) == 6
    for _, raw in rows:
        specs = speaker_questions(raw, name)
        assert len(specs) == 8
        for state, _, options in specs:
            assert name in raw and raw in state.values()
            assert set(state.values()) <= {name, raw}
            assert {"direct", "relate"} <= options.keys()
    with pytest.raises(ValueError):
        list(speaker_contrasts(" "))


@pytest.mark.parametrize("answers, expected, cost", [
    (([False],), "delegate", 1),
    (([True], [SCENE["id"], "direct", SCENE["name"], "exact"]), "run_scene", 3),
    (([True], [OTHER["id"], "direct", SCENE["name"], "exact"]), "clarify_scene", 3),
    (([True], [SCENE["id"], "relate", SCENE["name"], "exact"]), "clarify_scene", 3),
    (([True], [SCENE["id"], "direct", "午后阅读副本", "exact"]), "clarify_scene", 3),
    (([True], [SCENE["id"], "direct", SCENE["name"], "other"]), "clarify_scene", 3),
    (([True], [None, "direct", SCENE["name"], "exact"], ["devices"]), "delegate", 6),
    (([True], [None, "direct", SCENE["name"], "exact"], ["scene"], ["operate"]), "run_scene", 10),
    (([True], [None, "direct", SCENE["name"], "exact"], ["scene"], ["rule"]), "clarify_scene", 10),
    (([True], [None, "direct", SCENE["name"], "exact"], ["scene"], tie()), "clarify_scene", 10),
    (([True], tie(), ["scene"]), "clarify_scene", 6),
    ((tie(),), "clarify_scene", 1),
])
def test_compact_scene_questions_are_scored_together(answers, expected, cost):
    from home_scene_speaker_probe import compact_scene_review

    s = scorer(*answers)
    action, scene_id, ms = compact_scene_review(s, RAW, CATALOG["scenes"])
    assert (action, scene_id, ms) == (expected, SCENE["id"] if expected == "run_scene" else None, cost)
    assert s.option_votes.call_count == len(answers)
    if len(answers) > 1:
        specs, role = s.option_votes.call_args_list[1].args
        assert len(specs) == 4 and role == "default"
        assert all(RAW in state.values() for state, _, _ in specs)


@pytest.mark.parametrize("raw, expected", [
    (SCENE["name"], "run_scene"), ("我没说名称", "clarify_scene"),
    ("切到午后阅读和茶室待客", "clarify_scene"), ("午后阅读，午后阅读", "clarify_scene"),
])
def test_compact_does_not_guess_missing_or_conflicting_titles(raw, expected):
    from home_scene_speaker_probe import compact_scene_review

    s = scorer([True], [SCENE["id"]])
    action, scene_id, ms = compact_scene_review(s, raw, CATALOG["scenes"])
    assert (action, scene_id, ms) == (expected, SCENE["id"] if expected == "run_scene" else None, 3)
    assert len(s.option_votes.call_args_list[1].args[0]) == 1
