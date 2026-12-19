"""Check the optional context model through the real registered-scene interface."""

import hashlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
import home_scene_context as ctx

TITLE = "庭院用餐"
SCENE = {"id": "outdoor", "name": TITLE, "description": "打开庭院灯"}
CATALOG = {"revision": "6" * 64, "scenes": [SCENE]}
RAW = f"请运行{TITLE}吧"
CHECK = ["direct", TITLE, "run", "plain"]


def setup(monkeypatch, votes, answers, purpose="operate", raw=RAW):
    obj = object.__new__(hp.Scorer)
    obj.engine = SimpleNamespace(model=object())
    obj.args = SimpleNamespace(scene_intent_adapter="active", purpose_adapter="active")
    obj.ensure_loaded = Mock()
    obj.scene_context = object()
    obj.request_purpose = Mock(return_value={"purpose": purpose, "inference_ms": 17})
    trace = iter(answers)
    observed = []

    @contextmanager
    def capture(model, tokenizer, state, features, *, title_context):
        assert model is obj.engine.model and title_context
        assert state == {"用户原话": raw, "可用场景名称": [TITLE]}
        observed.append(state)
        yield
        features.append("context")

    def responses(items):
        for item in items:
            if item is hp.TiedDecision:
                raise hp.TiedDecision(0)
            yield item

    def score(specs, role):
        if role == "scene_intent":
            assert specs[0][0]["用户原话"] == raw
        else:
            assert role == "default"
        return responses(next(trace)), 10

    obj.option_votes = Mock(side_effect=score)
    monkeypatch.setattr(ctx, "capture", capture)
    monkeypatch.setattr(ctx, "assess", Mock(return_value=(votes, False)))
    return obj, observed


@pytest.mark.parametrize("purpose", ["operate", "read", "text", "help", "rule", "hold", "undo_latest",
                                     "undo_named", "clarify"])
def test_resolving_a_name_requires_actual_immediate_purpose(monkeypatch, purpose):
    obj, obs = setup(monkeypatch, 3, [[True], [None], ["scene"], CHECK], purpose)
    result = obj.registered_scene(RAW, CATALOG)
    assert len(obs) == 1
    obj.request_purpose.assert_called_once_with(RAW)
    assert result["action"] == ("run_scene" if purpose == "operate" else "clarify_scene")
    assert result["scene_id"] == ("outdoor" if purpose == "operate" else None)
    assert result["executed"] is False and result["inference_ms"] == 57
    assert result["revision"] == CATALOG["revision"]


@pytest.mark.parametrize("question,wrong", [(0, "relate"), (1, TITLE + "2"), (2, "other"),
                                            (3, "changed"), (1, hp.TiedDecision)])
def test_unanimous_projection_cannot_override_command_review(monkeypatch, question, wrong):
    answers = CHECK.copy()
    answers[question] = wrong
    obj, _ = setup(monkeypatch, 3, [[True], [None], ["unclear"], answers], "rule")
    result = obj.registered_scene(RAW, CATALOG)
    assert result["action"] == "clarify_scene" and result["inference_ms"] == 40
    obj.request_purpose.assert_not_called()


@pytest.mark.parametrize("choices,ballots,action", [
    ([[False]], 3, "delegate"),
    ([[True], [None], ["devices"]], 3, "delegate"),
    ([[True], [hp.TiedDecision], ["scene"]], 3, "clarify_scene"),
    ([[True], [None], [hp.TiedDecision]], 3, "clarify_scene"),
    ([[hp.TiedDecision]], 3, "clarify_scene"),
    ([[True], [None], ["scene"]], 2, "clarify_scene"),
    ([[True], [None], ["scene"]], 0, "clarify_scene"),
    ([[True], ["outdoor"], CHECK], 2, "run_scene"),
])
def test_do_not_promote_delegations_ties_or_disagreement(monkeypatch, choices, ballots, action):
    obj, _ = setup(monkeypatch, ballots, choices)
    result = obj.registered_scene(RAW, CATALOG)
    assert result["action"] == action and result["executed"] is False
    obj.request_purpose.assert_not_called()


@pytest.mark.parametrize("purpose,kept", [
    ("operate", False), ("hold", False), ("clarify", False), ("text", True),
    ("help", True), ("read", True), ("rule", True),
])
def test_zero_support_veto_preserves_existing_passive_routes(monkeypatch, purpose, kept):
    obj, _ = setup(monkeypatch, 0, [[True], ["outdoor"], CHECK], purpose)
    result = obj.registered_scene(RAW, CATALOG)
    assert result["action"] == ("run_scene" if kept else "clarify_scene")
    assert result["scene_id"] == ("outdoor" if kept else None)
    assert result["inference_ms"] == 47


@pytest.mark.parametrize("raw,extra,on", [(TITLE, False, True), ("开一下玄关灯", False, True),
                                           (TITLE + TITLE, False, True), (RAW, True, True), (RAW, False, False)])
def test_exact_names_multiple_scenes_and_unrelated_calls_keep_original_path(monkeypatch, raw, extra, on):
    obj, captured = setup(monkeypatch, 0, [[False]], raw=raw)
    if not on:
        obj.scene_context = None
    catalog = dict(CATALOG)
    if extra:
        catalog["scenes"] = [SCENE, dict(SCENE, id="second", name=TITLE + "副本")]
    assert obj.registered_scene(raw, catalog)["action"] == "delegate"
    assert not captured
    obj.request_purpose.assert_not_called()


@pytest.mark.parametrize("ending,resolved,expected", [
    ("模式", [TITLE, "模式"], True), ("场景", [TITLE, "场景"], True),
    ("模式", [TITLE, None], False), ("场景", [TITLE, "模式"], False),
    ("模式", [None, "模式"], False), ("模式", [TITLE + "模式", "模式"], False),
    ("模式", [hp.TiedDecision], False), ("模式", [TITLE, hp.TiedDecision], False),
    ("模式二", [TITLE, "模式"], False), ("场景灯", [TITLE, "场景"], False),
    ("副本", [TITLE, "场景"], False),
])
def test_nominated_scene_must_account_for_the_whole_mention(monkeypatch, ending, resolved, expected):
    raw = "打开" + TITLE + ending
    span = TITLE + ending
    obj, _ = setup(monkeypatch, 3, [[True], [SCENE["id"]], ["direct", span, "run", "plain"]], raw=raw)
    original = obj.option_votes.side_effect

    def review(specs, role):
        if role == "purpose":
            return iter(["operate", "direct"]), 7
        if "已登记的场景名称" not in specs[0][0]:
            return original(specs, role)
        assert role == "default" and len(specs) == 2
        assert all(state == {"用户原话": raw, "已登记的场景名称": TITLE} for state, _, _ in specs)
        assert {None, TITLE, span} <= specs[0][2].keys()

        def answers():
            for choice, item in zip(resolved, specs):
                if choice is hp.TiedDecision:
                    raise hp.TiedDecision(0)
                assert choice in item[2]
                yield choice

        return answers(), 9

    obj.option_votes.side_effect = review
    result = obj.registered_scene(raw, CATALOG)
    assert result["action"] == ("run_scene" if expected else "clarify_scene")
    assert result["scene_id"] == (SCENE["id"] if expected else None)
    assert result["inference_ms"] == 46 and result["executed"] is False
    obj.request_purpose.assert_not_called()


@pytest.mark.parametrize("ballots,purpose,source,index,wrong", [
    (2, "operate", "direct", None, None), (3, "hold", "direct", None, None),
    (3, "rule", "direct", None, None), (3, "operate", "relate", None, None),
    (3, "operate", "other", None, None), (3, "operate", "direct", 0, "relate"),
    (3, "operate", "direct", 1, None), (3, "operate", "direct", 1, TITLE + "模"),
    (3, "operate", "direct", 2, "other"), (3, "operate", "direct", 3, "changed"),
])
def test_type_review_cannot_override_other_checks(monkeypatch, ballots, purpose, source, index, wrong):
    raw = "执行" + TITLE + "模式"
    checks = ["direct", TITLE + "模式", "run", "plain"]
    if index is not None:
        checks[index] = wrong
    obj, _ = setup(monkeypatch, ballots, [[True], [SCENE["id"]], checks], raw=raw)
    original = obj.option_votes.side_effect
    obj.option_votes.side_effect = lambda items, role: (
        (iter([purpose, source]), 7) if role == "purpose" else original(items, role))
    result = obj.registered_scene(raw, CATALOG)
    assert result["action"] == "clarify_scene" and result["scene_id"] is None
    assert result["executed"] is False and result["inference_ms"] == 37
    assert obj.option_votes.call_count == 4


def test_unresolved_title_cannot_be_filled_by_a_type_vote(monkeypatch):
    raw = "请执行" + TITLE + "模式"
    votes = [[True], [None], ["scene"], ["direct", TITLE + "模式", "run", "plain"]]
    obj, _ = setup(monkeypatch, 3, votes, raw=raw)
    result = obj.registered_scene(raw, CATALOG)
    assert result["action"] == "clarify_scene" and result["executed"] is False
    obj.request_purpose.assert_not_called()


@pytest.mark.parametrize("last,expected", [
    ([0, 0, 1, 0, -1], True),
    ([0, 0, 1, 0, 0], False),
    ([0, 0, 1, 0, 1], False),
    ([0, 1, 1, 0, -1], False),
    ([0, 0, 1, 2, -1], False),
    ([2, 0, 1, 0, -1], False),
])
def test_partial_scope_requires_all_layers_and_the_binary_veto(last, expected):
    features = np.ones((3, 5, 1), dtype=np.float32)
    weights = np.zeros((3, 5, 5), dtype=np.float32)
    weights[:2, 0] = [0, 0, 1, 0, -1]
    weights[2, 0] = last
    model = np.zeros_like(features), weights
    assert ctx.assess(features, model) == (0, expected)
    assert ctx.readout(features, model) == 0


@pytest.mark.parametrize("choices", [[[False]], [[True], [None], ["devices"]]])
@pytest.mark.parametrize("partial", [True, False])
def test_partial_scope_can_only_request_clarification(monkeypatch, choices, partial):
    raw = f"运行{TITLE}，保持帘子现在的位置"
    obj, observed = setup(monkeypatch, 0, choices, raw=raw)
    ctx.assess.return_value = (0, partial)
    result = obj.registered_scene(raw, CATALOG)
    assert result["action"] == ("clarify_scene" if partial else "delegate")
    assert result["scene_id"] is None and result["executed"] is False
    assert result["inference_ms"] == len(choices) * 10
    assert len(observed) == 1 and obj.option_votes.call_count == len(choices)
    obj.request_purpose.assert_not_called()


def test_pin_and_validate_the_feature_contract(tmp_path):
    file = tmp_path / "context.npz"
    center, weights = (np.ones(shape, np.float32) for shape in ((3, 5, 4096), (3, 20480, 5)))

    def save(**fields):
        np.savez(file, **fields)
        return hashlib.sha256(file.read_bytes()).hexdigest()

    digest = save(center=center, weights=weights)
    a, b = ctx.load_context(file, digest)
    assert not a.flags.writeable and not b.flags.writeable
    for p, h in [(file, "a" * 64), (file, None), (None, digest)]:
        with pytest.raises(ValueError):
            ctx.load_context(p, h)
    for extra in (dict(center=center[:, :3]), dict(weights=weights[:, :, :4]),
                  dict(weights=np.zeros_like(weights)), dict(weights=np.full_like(weights, np.inf)),
                  dict(center=center.astype(np.float64)), dict(other=np.ones(1))):
        with pytest.raises(ValueError):
            ctx.load_context(file, save(**{"center": center, "weights": weights, **extra}))
