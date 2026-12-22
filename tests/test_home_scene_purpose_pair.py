"""The second local model request may consume only its own text-only forward."""

import json
import time
import weakref
from email.message import Message
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import home_decision_provider as provider
import home_joint_ballot as joint
import pytest
from home_room_request_purpose import purpose_question


@pytest.mark.parametrize("change", ["text", "options", "order", "question", "state", "engine",
                                    "expired", "layers", "none", "tie"])
def test_purpose_consumption_is_exact_and_single_use(change, monkeypatch):
    text = "  帮我开灯。 "
    state, question, options = purpose_question(text)
    original = (state, question, options)
    model = Mock()
    scorer = SimpleNamespace(engine=SimpleNamespace(model=model), room_adapters=Mock(),
                             winning_action=provider.Scorer.winning_action)
    item = joint.PurposeBallot("1" * 32)
    probs = [1.0] + [0.] * (len(options) - 1)
    if change == "tie":
        probs[:2] = [.5, .5]
    item.deadline = time.monotonic() + (-1 if change == "expired" else 5)
    item.prepared = (weakref.ref(model), joint._purpose_key(text, *original),
                     ["f"], [16, 24, "f"], ("offsets", "units"), probs)
    monkeypatch.setattr("home_target_score.option_probabilities", lambda x: x)
    features, mentions = [], []
    review = SimpleNamespace(layers=[0] if change == "layers" else [])
    options = dict(options)
    if change == "options":
        options[next(iter(options))] += "?"
    if change == "order":
        options = dict(reversed(options.items()))
    if change == "question":
        question += "?"
    if change == "state":
        state = {}
    if change == "engine":
        scorer.engine.model = Mock()
    spec = (state, question, options)
    args = (scorer, text.strip() if change == "text" else text, spec, features, review, mentions)
    if change == "tie":
        with pytest.raises(provider.TiedDecision):
            item.consume(*args)
    elif change == "none":
        assert item.consume(*args) == (next(iter(options)), 0)
        assert item.matched
        assert features == ["f"] and review.layers == [16, 24, "f"]
        assert mentions == [(text, "offsets", "units")]
        scorer.room_adapters.select.assert_called_once_with("purpose")
    else:
        assert item.consume(*args) is None
        assert not features and not mentions and review.layers == ([0] if change == "layers" else [])
        scorer.room_adapters.select.assert_not_called()
    assert item.prepared is None
    assert item.consume(scorer, text, original, [], SimpleNamespace(layers=[]), []) is None


def post(server, prefix, payload, turn, text="帮我开灯", *, authenticated=True):
    handler = object.__new__(provider.Handler)
    handler.server = server
    handler.path = "/v1/chat/completions"
    if turn is not None and prefix in (provider.SCENE_CATALOG_PREFIX, provider.ROOM_LAMP_GOALS_PREFIX):
        payload = {**payload, "office_turn": turn}
    envelope = dict(model=provider.MODEL, messages=[
        dict(role="system", content=prefix + json.dumps(payload)),
        dict(role="user", content=text)])
    body = json.dumps(envelope).encode()
    handler.headers = Message()
    handler.headers["Content-Type"] = "application/json"
    handler.headers["Content-Length"] = str(len(body))
    if authenticated:
        handler.headers["Authorization"] = "Bearer test"
    handler.rfile = BytesIO(body)
    handler.reply = lambda status, response: status
    return handler.do_POST()


@pytest.mark.parametrize("case", ["same", "new", "missing", "bad", "interrupted", "off",
                                  "named", "other_schema", "clarify", "run_scene"])
@pytest.mark.parametrize("stage", [False, True])
def test_authenticated_split_turn_only_for_delegated_device_frame(case, stage):
    offered = []
    received = []

    def scene(raw, catalog, *, purpose_ballot=None):
        assert set(catalog) == {"scenes", "revision"}
        offered.append(purpose_ballot)
        if purpose_ballot is not None:
            purpose_ballot.prepared = object()
            purpose_ballot.finish = Mock()
        return {"action": case if case in ("clarify", "run_scene") else "delegate"}

    def room(raw, data, *, purpose_ballot=None):
        assert "office_turn" not in data
        received.append(purpose_ballot)
        return {"action": "read"}

    server = SimpleNamespace(authorization=b"Bearer test", joint_scene_purpose=case != "off",
                             score=SimpleNamespace(registered_scene=scene, observed_room=room,
                                                   args=SimpleNamespace(stage_group_purpose=stage)))
    catalog = dict(revision="e" * 64, scenes=[dict(name="午休", id="rest", description="遮光")])
    raw = "运行午休" if case == "named" else "帮我开灯"
    turn = {"missing": None, "bad": "not-a-nonce"}.get(case, "a" * 32)
    assert post(server, provider.SCENE_CATALOG_PREFIX, catalog, turn, raw, authenticated=False) == 401
    assert not offered
    if case == "bad":
        assert post(server, provider.SCENE_CATALOG_PREFIX, catalog, turn, raw) == 400
        assert not offered
        return
    assert post(server, provider.SCENE_CATALOG_PREFIX, catalog, turn, raw) == 200
    assert (offered[0] is None) == (case in ("off", "named", "missing"))
    if case == "interrupted":
        assert post(server, provider.SCENE_CATALOG_PREFIX, {}, turn) == 400
    snapshot = dict(observed_at="2026-12-20T00:00:00Z", completed_power_changes=[], latest_change=None,
                    devices=[dict(label="灯1", product_type=3, online=True, state={"power": False})])
    prefix = provider.ROOM_HISTORY_PREFIX
    if case != "other_schema":
        prefix = provider.ROOM_LAMP_GOALS_PREFIX
        snapshot.update(brightness_request={"amounts": [], "step_pp": 10}, lamp_kelvin_choices={"灯1": [3000]})
    assert post(server, prefix, snapshot, "b" * 32 if case == "new" else turn, raw) == 200
    assert post(server, prefix, snapshot, turn, raw) == 200
    assert received == [offered[0] if case == "same" else None, None]
    if offered[0] is not None:
        if stage and case == "same":
            offered[0].finish.assert_called_once_with({"action": "read"})
        else:
            offered[0].finish.assert_not_called()


@pytest.mark.parametrize("change", [
    "none", "late", "missing", "wrong_owner", "executed", "single", "one_member", "tie", "same_key_new_model",
    "incomplete", "veto", "partial", "store_gone",
])
def test_only_complete_matched_group_can_publish_a_first_purpose(change):
    ballot = joint.PurposeBallot("1" * 32)
    store = Mock()
    store.signature = ("weights", 4)
    slot = SimpleNamespace(store=store, eligible=change != "veto", expected=2,
                           seen=1 if change == "partial" else 2, key=b"key",
                           candidate=None if change == "incomplete" else (17, 18))
    ballot.stage(slot)
    if change == "same_key_new_model":
        store.signature = ("weights", 5)
    if change == "store_gone":
        import gc

        del store, slot
        gc.collect()
        assert ballot.staged[0]() is None
    ballot.deadline = time.monotonic() + (-1 if change == "late" else 2)
    ballot.matched = change != "wrong_owner"
    result = dict(action="turn_off", target="group", members=["a", "b"], executed=False)
    if change == "executed":
        result["executed"] = True
    if change == "single":
        result["target"] = "a"
    if change == "one_member":
        result["members"] = ["a"]
    if change == "tie":
        result["action"] = "clarify"
    if change == "missing":
        del result["executed"]
    ballot.finish(result)
    assert ballot.staged is None
    ballot.finish(dict(action="turn_on", target="group", members=["a", "b"], executed=False))
    if change == "none":
        store.insert.assert_called_once_with(b"key", (17, 18))
    elif change != "store_gone":
        store.insert.assert_not_called()
