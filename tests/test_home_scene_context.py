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
    monkeypatch.setattr(ctx, "readout", Mock(return_value=votes))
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


def test_fit_speech_on_disjoint_contexts():
    from scene_speech_contrast import contrast_rows, fit_discussion, fresh_contrasts

    train, held = list(contrast_rows()), list(fresh_contrasts())
    assert len(train) == len({r[2] for r in train}) == 480
    assert len(held) == len({r[2] for r in held}) == 96
    assert not set(t for _, t, _ in train) & set(t for _, t, _ in held)
    assert not {s.replace(t, "{}") for _, t, s in train} & {s.replace(t, "{}") for _, t, s in held}
    assert all(s.count(t) == 1 for _, t, s in train + held)
    data = np.random.default_rng(21).normal(size=(24, 3, 5, 24)).astype(np.float32)
    labels = ["directive", "discussion"] * 12
    center, weights = fit_discussion(data, labels)
    for item, label in zip(data, labels, strict=True):
        assert ctx.discussion_veto(item, (None, None, center, weights)) == (label == "discussion")
    for x, classes in [(data * 0, labels), (data, labels[:-1]), (data, ["directive"] * 24)]:
        with pytest.raises(ValueError):
            fit_discussion(x, classes)


def test_pinned_speech_weights_and_unanimity(tmp_path):
    path = tmp_path / "context.npz"
    center = np.ones((3, 5, 4096), np.float32)
    params = dict(center=center, weights=np.ones((3, 20480, 5), np.float32),
                  speech_center=center, speech_weights=np.ones((3, 20480), np.float32))

    def load(**changes):
        np.savez(path, **{**params, **changes})
        return ctx.load_context(path, hashlib.sha256(path.read_bytes()).hexdigest())

    model = load()
    assert len(model) == 4 and not any(item.flags.writeable for item in model)
    assert ctx.readout(center * 2, model) == ctx.readout(center * 2, model[:2])
    assert ctx.discussion_veto(center * 2, model)
    assert not ctx.discussion_veto(center * 2, model[:2])
    for i in range(3):
        features = center * 2
        features[i] = 0
        assert not ctx.discussion_veto(features, model)
    for change in (dict(speech_weights=np.ones(3, np.float32)), dict(speech_center=center[1:]),
                   dict(speech_center=np.full_like(center, np.nan)), dict(speech_center=center * 0)):
        with pytest.raises(ValueError):
            load(**change)


@pytest.mark.parametrize("purpose", ["operate", "hold", "read", "help", "rule", "text", "clarify"])
def test_speech_veto_preserves_non_actuating_routes(monkeypatch, purpose):
    obj, _ = setup(monkeypatch, 3, [[True], [SCENE["id"]], CHECK], purpose)
    monkeypatch.setattr(ctx, "discussion_veto", lambda features, model: True)
    result = obj.registered_scene(RAW, CATALOG)
    passive = purpose in ("read", "help", "rule", "text")
    assert result["action"] == ("run_scene" if passive else "clarify_scene")
    assert result["scene_id"] == (SCENE["id"] if passive else None)
    assert result["inference_ms"] == (47 if passive else 37)
    assert result["executed"] is False
    obj.request_purpose.assert_called_once_with(RAW)


def test_speech_veto_prevents_reconsideration_without_extra_forward(monkeypatch):
    obj, _ = setup(monkeypatch, 3, [[True], [None], ["scene"]])
    monkeypatch.setattr(ctx, "discussion_veto", lambda features, model: True)
    result = obj.registered_scene(RAW, CATALOG)
    assert result["action"] == "clarify_scene" and result["scene_id"] is None
    assert result["executed"] is False and result["inference_ms"] == 30
    obj.request_purpose.assert_not_called()


@pytest.mark.parametrize("purpose", ["operate", "hold", "text", "help", "read", "rule", "undo_latest",
                                      "undo_named", "clarify"])
def test_missing_name_needs_grounded_object_and_standalone_purpose(monkeypatch, purpose):
    # Even if the scene mention is explicit, retain the original device fallback
    # when the independent purpose decision conflicts with immediate execution.
    finish = CHECK if purpose == "operate" else ["devices"]
    obj, _ = setup(monkeypatch, 3, [[True], [None], finish], purpose)
    obj.scene_context = (None,) * 4
    monkeypatch.setattr(ctx, "discussion_veto", lambda *_: False)
    original = obj.option_votes.side_effect

    def respond(specs, role):
        if len(specs) < 4 or "已登记的场景名称" not in specs[-1][0]:
            return original(specs, role)
        assert all(RAW in state.values() for state, _, _ in specs)
        assert specs[-1][0]["已登记的场景名称"] == TITLE
        assert set(specs[-1][2]) == {"saved", "devices", "other"}
        if role == "default":
            assert len(specs) == 5 and TITLE in specs[1][2] and None in specs[1][2]
            return iter([*CHECK, "saved"]), 12
        assert role == "purpose" and len(specs) == 4
        return iter(["operate", "start", "start", "saved"]), 13

    obj.option_votes.side_effect = respond
    result = obj.registered_scene(RAW, CATALOG)
    assert result["action"] == ("run_scene" if purpose == "operate" else "delegate")
    assert result["scene_id"] == ("outdoor" if purpose == "operate" else None)
    assert result["executed"] is False and result["inference_ms"] == 72
    obj.request_purpose.assert_called_once_with(RAW)


@pytest.mark.parametrize("role,idx,wrong", [
    ("default", 0, "relate"), ("default", 1, TITLE + "灯"), ("default", 2, "other"),
    ("default", 3, "changed"), ("default", 4, "devices"), ("default", 4, hp.TiedDecision),
    ("purpose", 0, "hold"), ("purpose", 1, "other"), ("purpose", 2, "other"),
    ("purpose", 3, "devices"), ("purpose", 3, hp.TiedDecision),
])
def test_disagreement_cannot_expand_a_device_command(monkeypatch, role, idx, wrong):
    raw = "把" + TITLE + "的灯打开"
    obj, _ = setup(monkeypatch, 3, [[True], [None], ["devices"]], raw=raw)
    obj.scene_context = (None,) * 4
    monkeypatch.setattr(ctx, "discussion_veto", lambda *_: False)
    original = obj.option_votes.side_effect

    def respond(specs, mode):
        if len(specs) < 4:
            return original(specs, mode)
        assert all(raw in state.values() for state, _, _ in specs)
        votes = [*CHECK, "saved"] if mode == "default" else ["operate", "start", "start", "saved"]
        if mode == role:
            votes[idx] = wrong

        def choose():
            for item in votes:
                if item is hp.TiedDecision:
                    raise hp.TiedDecision(0)
                yield item
        return choose(), 11

    obj.option_votes.side_effect = respond
    result = obj.registered_scene(raw, CATALOG)
    assert result["action"] == "delegate" and result["scene_id"] is None
    assert result["inference_ms"] == (41 if role == "default" else 52)
    obj.request_purpose.assert_not_called()


@pytest.mark.parametrize("veto,ballots,name", [(True, 3, None), (False, 2, None), (False, 3, hp.TiedDecision)])
def test_missing_name_review_skips_discussion_weak_intent_and_ties(monkeypatch, veto, ballots, name):
    obj, _ = setup(monkeypatch, ballots, [[True], [name], ["devices"]])
    obj.scene_context = (None,) * 4
    monkeypatch.setattr(ctx, "discussion_veto", lambda *_: veto)
    obj.review_scene_referent = Mock(side_effect=AssertionError("unexpected review"))
    assert obj.registered_scene(RAW, CATALOG)["action"] == "delegate"
    obj.review_scene_referent.assert_not_called()


@pytest.mark.parametrize("raw,intent,name,review,expected", [
    (TITLE, 0, 0, 0, "run_scene"),
    (TITLE, 1, None, 0, "delegate"),
    (TITLE, None, 0, 0, "clarify_scene"),
    (TITLE, 0, None, 0, "clarify_scene"),
    (RAW, 0, 0, 0, "run_scene"),
    (RAW, 0, 0, None, "clarify_scene"),
    (RAW, 1, 0, 0, "delegate"),
    (RAW, 0, 1, 0, "clarify_scene"),
])
def test_joint_scene_voting_keeps_serial_gates_and_accounts_once(monkeypatch, raw, intent, name, review, expected):
    import home_joint_ballot as joint
    import home_target_score as target

    obj, observed = setup(monkeypatch, 2, [], raw=raw)
    del obj.option_votes
    obj.args.joint_scene_name = True
    if raw != TITLE:
        joint.SceneSchedule(obj, raw, CATALOG).record()
    obj.engine.template = SimpleNamespace(truncation_strategy="left")
    adapters = SimpleNamespace(active=None, paired_prefill=True)
    adapters.select = lambda role: setattr(adapters, "active", role)
    obj.room_adapters = adapters
    pairs = []

    def result(row, idx):
        size = len(row[1]["options"])
        if idx is None:
            return [1 / size] * size
        return [float(i == idx) for i in range(size)]

    def single(engine, rows):
        assert len(rows) == 1 and engine.template.truncation_strategy == "raise"
        if adapters.active == "scene_intent":
            return [result(rows[0], intent)], 3
        assert adapters.active == "default"
        return [result(rows[0], 2)], 5

    def combined(engine, active, left, right, score, roles, *, separate_attention):
        assert separate_attention
        assert engine.template.truncation_strategy == "raise" and active.active == roles[0]
        assert all(raw in state.values() for state, _ in [*left, *right])
        pairs.append(roles)
        if raw == TITLE:
            assert roles == ("scene_intent", "default") and len(right) == 1
            return [result(left[0], intent)], [result(right[0], name)], 11
        assert roles == ("default", "default") and len(right) == 4
        from home_room_request_purpose import scene_command_review

        specs = scene_command_review(raw, TITLE)
        picks = [list(spec[2]).index(k) if review == 0 else None for spec, k in zip(specs, CHECK, strict=True)]
        return [result(left[0], name)], [result(row, i) for row, i in zip(right, picks, strict=True)], 11

    monkeypatch.setattr(target, "score_option_rows", single)
    monkeypatch.setattr(target, "option_probabilities", lambda response: response)
    monkeypatch.setattr(joint, "_score_roles", combined)
    answer = obj.registered_scene(raw, CATALOG)
    assert answer["action"] == expected and answer["executed"] is False
    assert answer["scene_id"] == (SCENE["id"] if expected == "run_scene" else None)
    assert bool(observed) == (raw != TITLE)
    assert len(pairs) == int(raw == TITLE or intent == 0)
    fallback = 5 if intent == 0 and name != 0 else 0
    assert answer["inference_ms"] == (0 if raw == TITLE else 3) + 11 * len(pairs) + fallback
    assert obj.engine.template.truncation_strategy == "left"


def test_scene_schedule_only_follows_actual_review(monkeypatch):
    from home_joint_ballot import SceneSchedule

    obj, _ = setup(monkeypatch, 2, [[False], [True], [None], ["unclear"], [True], ["outdoor"], CHECK])
    obj.args.joint_scene_name = True
    assert obj.registered_scene(RAW, CATALOG)["action"] == "delegate"
    assert not obj._scene_schedules
    assert obj.registered_scene(RAW, CATALOG)["action"] == "clarify_scene"
    assert not obj._scene_schedules
    assert obj.registered_scene(RAW, CATALOG)["action"] == "run_scene"
    assert not SceneSchedule(obj, RAW + " ", CATALOG).repeat
    assert not SceneSchedule(obj, RAW, dict(CATALOG, revision="7" * 64)).repeat
    assert not SceneSchedule(obj, RAW, dict(CATALOG, scenes=[dict(SCENE, id="another")])).repeat
    assert SceneSchedule(obj, RAW, CATALOG).repeat
    assert not SceneSchedule(obj, RAW, CATALOG).repeat


def test_scene_hints_are_bounded_digests_and_do_not_keep_decisions():
    from home_joint_ballot import SceneSchedule

    obj = SimpleNamespace()
    for index in range(33):
        SceneSchedule(obj, RAW + str(index), CATALOG).record()
    assert len(obj._scene_schedules) == 32
    assert all(type(k) is bytes and len(k) == 32 and v is True for k, v in obj._scene_schedules.items())
    assert not SceneSchedule(obj, RAW + "0", CATALOG).repeat
    assert SceneSchedule(obj, RAW + "1", CATALOG).repeat
    assert not SceneSchedule(SimpleNamespace(), RAW + "2", CATALOG).repeat
