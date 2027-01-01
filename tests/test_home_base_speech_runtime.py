"""Synthetic-only checks for a shared engine and strictly bound offline review."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_speech_runtime as runtime

    return runtime


def test_readout_bundle_binds_every_view(api, tmp_path):
    kit = "e" * 64
    weights = tmp_path / "synthetic.safetensors"
    tensors = {
        f"{i}_{v}_{key}": torch.full(shape, 1.0, dtype=torch.float64)
        for i in (*api.layers.LAYERS, "final")
        for v in api.layers.VIEWS
        for key, shape in (("center", (4,)), ("weight", (4,)), ("intercept", ()))
    }

    def store(**kwargs):
        data = save(tensors | kwargs, metadata={"kit": kit, "version": api.layers.VERSION})
        weights.write_bytes(data)
        return api.sha(data)

    digest = store()
    models = api.readouts(weights, digest, kit)
    assert len(models) == 9
    assert api.layers.margins(models, torch.ones(2, 3, 3, 4) * 2, kit=kit) == [3, 3]
    with pytest.raises(ValueError, match="digest"):
        api.readouts(weights, "a" * 64, kit)
    with pytest.raises(ValueError, match="metadata"):
        api.readouts(weights, digest, "a" * 64)
    for bad in (torch.ones(4), torch.ones(3).double(), torch.zeros(4).double(), torch.tensor(float("inf"))):
        with pytest.raises(ValueError, match="tensors"):
            api.readouts(weights, store(final_choice_weight=bad), kit)
    with pytest.raises(ValueError, match="unexpected_speech_tensors"):
        api.readouts(weights, store(extra=torch.ones(1)), kit)
    del tensors["16_mean_center"]
    with pytest.raises(ValueError, match="tensors"):
        api.readouts(weights, store(), kit)


@pytest.mark.parametrize("vote", [True, False])
def test_advisor_rejects_wrong_turn_timing_or_kit(api, monkeypatch, vote):
    p = api.protocol
    pin = p.key("a" * 64, "b" * 64, "c" * 64)
    message = p.packet("开壁灯，台灯别动", pin)
    sent = []
    received = []
    monkeypatch.setattr(p.wire, "check_peer", lambda conn: None)
    monkeypatch.setattr(p.wire, "receive", lambda conn: message)
    monkeypatch.setattr(p.wire, "send", lambda conn, result: sent.append(result))

    class Fake:
        def settimeout(self, n):
            assert n == 2

    def classify(text):
        received.append(text)
        return vote

    handler = p.handler(lambda data: pytest.fail("no plan"), classify, pin)
    handler(Fake())
    (result,) = sent
    assert received == [message["text"]] and p.checked(message, result, pin) is vote
    with pytest.raises(ValueError, match="replayed"):
        handler(Fake())
    for wrong in (
        dict(message, text="关壁灯，台灯别动"),
        dict(message, id="e" * 32),
        dict(message, plan="stop"),
        dict(message, kit="c" * 64),
    ):
        with pytest.raises(ValueError):
            p.checked(wrong, result, pin)
    for edit in ({"immediate": 1}, {"immediate": not vote}, {"elapsed_ms": -1}, {"executed": False}):
        with pytest.raises(ValueError):
            p.checked(message, result | edit, pin)


def test_only_isolated_reviewer_can_use_the_private_readout(monkeypatch):
    from test_mentor_keep_review import keep, native, packet, roles, stub

    from ldm.mentor import pair_review

    req = packet()
    seen = stub(monkeypatch)
    calls = []

    def wrapped(text, score, complete, suggest, *, check_coverage, speech_check):
        assert check_coverage and score is None
        calls.append(text)
        return roles() if speech_check(text) else {"source": "independent_pair", "reason": "not_immediate"}

    original = native._pair_opinion
    monkeypatch.setattr(pair_review, "_evaluate", wrapped)
    for approved in (True, False):
        result = keep.study_speech(req, speech_check=lambda text: approved)
        assert (keep.checked(req, result) is not None) is approved
    assert seen == calls == [req["text"], req["text"]]
    assert native._pair_opinion is original
    with pytest.raises(ValueError):
        keep.study_speech(req, speech_check=None)
    with pytest.raises(ValueError):
        keep.evaluate(dict(req, speech_check=True))
    assert len(seen) == 2


def test_reviewed_listener_binds_all_four_artifacts(api):
    p = api.protocol
    pins = [c * 64 for c in "abcd"]
    key = p.reviewed_key(*pins)
    assert key != p.key(*pins[:3])
    for i in range(4):
        other = pins.copy()
        other[i] = "f" * 64
        assert p.reviewed_key(*other) != key
        other[i] = "not-pinned"
        with pytest.raises(ValueError):
            p.reviewed_key(*other)


@pytest.mark.parametrize("reviewed,lighting", [(False, False), (True, False), (True, True)])
def test_isolated_worker_loads_one_pinned_engine_and_restricts_socket(
    api, tmp_path, monkeypatch, reviewed, lighting
):
    import sys
    from types import SimpleNamespace as NS

    import home_base_preview_worker as worker
    import home_base_replay as replay
    import home_base_reviewed_room as overlay
    import home_base_room_kit as room
    import home_base_room_service as service
    import home_base_set_session as sets

    events = []
    model = torch.nn.Identity()
    head = torch.nn.Identity()
    engine = NS(model=model, template=NS(tokenizer=object()))
    loaded = []
    parent = tmp_path / "room.json"
    parent.write_bytes(b"synthetic")
    kit, cat, digest = api.sha(parent.read_bytes()), "2" * 64, "3" * 64
    pin = api.protocol.key(kit, cat, digest)
    review_pin = "4" * 64
    directory = tmp_path / "reviews"
    extra = {}
    options = dict(registered_names=True, lamp_sets=True)
    session = service.session_key(kit, cat, **options)
    adapter = tmp_path / "request" / "planner" / "core" / "adapter"
    monkeypatch.setattr(api.os, "environ", api.os.environ.copy())
    monkeypatch.setattr(api.os, "umask", lambda mask: events.append(mask) or 0o022)
    monkeypatch.setattr(api.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(api.protocol.wire, "check_owner", lambda *args, **kwargs: None)
    monkeypatch.setattr(api, "readouts", lambda *args: ("readout",))
    monkeypatch.setattr(room, "_checked", lambda *args: (None, "train", None, None, None, None))
    monkeypatch.setattr(replay, "checked_adapter", lambda path, train: events.append((path, train)))
    monkeypatch.setattr(replay, "load_engine", lambda m, a: loaded.append((m, a)) or engine)
    monkeypatch.setitem(
        sys.modules,
        "swift.model.decision_head",
        NS(
            get_scoring_head=lambda m: head if m is model else None,
            maybe_load_trained_scoring_head=lambda m, a: m is model and a == str(adapter),
        ),
    )
    monkeypatch.setattr(sets, "build", lambda factory, score: score)

    def responder(key, path, pinned_catalog, score, **kw):
        assert (key, path, pinned_catalog, kw) == (session, tmp_path, cat, options)
        return score

    monkeypatch.setattr(service, "responder", responder)
    if reviewed:
        extra = dict(reviews=directory, review_pin=review_pin)
        pin = api.protocol.reviewed_key(kit, cat, digest, review_pin)
        if lighting:
            import home_base_light_intent as intent

            training = "5" * 64
            extra["lighting_training"] = training
            expected = intent.metadata(kit, training)
            keys = [kit, cat, digest, review_pin, training]
            next_pin = api.protocol.lighting_key(*keys)
            assert pin != next_pin
            pin = next_pin
            for i in range(len(keys)):
                other = keys.copy()
                other[i] = "a" * 64
                assert api.protocol.lighting_key(*other) != pin

            def only_lighting(path, digest_pin, kit_pin, spec):
                assert (path, digest_pin, kit_pin, spec) == (tmp_path, digest, kit, expected)
                return ("readout",)

            monkeypatch.setattr(api, "_readouts", only_lighting)
            monkeypatch.setattr(api, "readouts", lambda *args: pytest.fail("wrong purpose"))
        session = service.session_key(review_pin, cat, room_options=True, **options)

        def prepare(m, root, bundle, digest):
            assert (m, root, bundle, digest) == ("base", tmp_path, directory, review_pin)
            return "train", lambda score: score

        monkeypatch.setattr(overlay, "prepare", prepare)
        monkeypatch.setattr(service, "catalog", lambda path, digest: {})
        monkeypatch.setattr(service, "_registered_names", lambda data: {})
        monkeypatch.setattr(room, "_checked", lambda *args: pytest.fail("unexpected legacy planner"))
    monkeypatch.setattr(api.protocol, "handler", lambda plan, judge, key: (plan, judge, key))

    def classify(e, h, score, models, bound, text):
        assert e is engine and h is head and score is plan_score[0]
        assert models == ("readout",) and bound == kit and text == "开壁灯"
        return False

    monkeypatch.setattr(api, "classify", classify)
    plan_score = []

    def listen(path, key, handler, *, requests, seconds):
        plan, judge, worker_pin = handler
        assert events[-1] == 0o077 and path == tmp_path and key == worker_pin == pin
        assert not model.training and not head.training
        assert engine.max_batch_size == 4 and engine.template.truncation_strategy == "raise"
        plan_score.append(plan)
        assert judge("开壁灯") is False
        raise OSError("listener_failed")

    monkeypatch.setattr(worker, "listen", listen)
    args = (tmp_path, "base", tmp_path, kit, tmp_path, cat, tmp_path, digest)
    with pytest.raises(ValueError, match="lighting_requires_reviewed_room"):
        api.serve(*args, seconds=2, requests=1, lighting_training="5" * 64)
    with pytest.raises(OSError, match="listener_failed"):
        api.serve(*args, seconds=2, requests=1, **extra)
    for partial in (dict(reviews=directory), dict(review_pin=review_pin)):
        with pytest.raises(ValueError, match="missing_review_bundle"):
            api.serve(*args, seconds=2, requests=1, **partial)
    if reviewed:

        def changed(*params):
            parent.write_bytes(b"changed")
            return prepare(*params)

        monkeypatch.setattr(overlay, "prepare", changed)
        with pytest.raises(ValueError, match="digest_mismatch"):
            api.serve(*args, seconds=2, requests=1, **extra)
        with pytest.raises(ValueError, match="digest_mismatch"):
            api.serve(*args, seconds=2, requests=1, **extra)
    assert loaded == [("base", adapter)]
    assert events == [(adapter, "train")] * 2 + [0o077, 0o022]
