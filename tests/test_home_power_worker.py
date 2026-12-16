"""Verify staged classifier launch without running a model or accessing the gateway."""
import hashlib
import json
from types import SimpleNamespace

import pytest
import home_decision_worker as worker


def prepare(root):
    for name in worker.POWER_MODULES:
        (root / name).write_text("# test module", encoding="utf-8")
    pinned = {}
    for view in reversed(worker.POWER_VIEWS):
        payload = ("dummy-" + view).encode()
        (root / f"power-{view}.npz").write_bytes(payload)
        pinned[view] = hashlib.sha256(payload).hexdigest()
    return pinned


def test_family_resolution_requires_pinned_model_and_two_reference_votes(tmp_path, monkeypatch):
    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda _, args: calls.append(args))
    monkeypatch.setattr(worker, "os", env)
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    profile = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                   room_history_package="room-v4-" + "0"*64, curtain_adapter="intent", member_adapter="member",
                   room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True,
                   reuse_room_prefix=True, batch_group_direction=True, power_review=prepare(tmp_path))
    config = tmp_path / "worker.json"
    for opts in ({}, {"review_named_family": False}, {"review_named_family": True}):
        config.write_text(json.dumps({**profile, **opts}), encoding="utf-8")
        worker.main()
    original, disabled, tested = calls
    assert original == disabled and tested == [*original, "--review-named-family"]
    for change in ({"defer_lamp_reference": True}, {"batch_group_direction": False}, {"review_named_family": 1},
                   {"power_review": None}):
        cfg = {**profile, "review_named_family": True, **change}
        if cfg["power_review"] is None:
            del cfg["power_review"]
        config.write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="Named family review"):
            worker.main()
    assert len(calls) == 3


def test_profile_keeps_every_prior_argument_and_adds_only_pinned_read_only_inputs(tmp_path, monkeypatch):
    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda _, args: calls.append(args))
    monkeypatch.setattr(worker, "os", env)
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    profile = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                   room_history_package="room-v4-" + "0"*64, curtain_adapter="intent", member_adapter="member",
                   room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True,
                   reuse_room_prefix=True, scene_intent_adapter="scene")
    config = tmp_path / "worker.json"
    config.write_text(json.dumps(profile), encoding="utf-8")
    worker.main()
    views = prepare(tmp_path)
    config.write_text(json.dumps({**profile, "power_review": views}), encoding="utf-8")
    worker.main()
    previous, current = calls
    tail = ["--power-veto", "/app/power-decision.npz", "--power-veto-sha256", views["decision"],
            "--utterance-veto", "/app/power-utterance_end.npz", "/app/power-utterance_mean.npz",
            "--utterance-veto-sha256", views["utterance_end"], views["utterance_mean"]]
    assert current[-len(tail):] == tail
    remainder = current[:-len(tail)]
    for name in [*worker.POWER_MODULES, *[f"power-{k}.npz" for k in worker.POWER_VIEWS]]:
        mount = f"type=bind,src={tmp_path / name},dst=/app/{name},readonly"
        index = remainder.index(mount)
        assert remainder[index - 1] == "--mount"
        del remainder[index - 1:index + 1]
    assert remainder == previous


@pytest.mark.parametrize("reason", [
    "missing", "extra", "duplicate", "boolean", "capital", "null", "misordered", "truncated", "module", "profile",
])
def test_rejects_incomplete_or_unverified_profile(tmp_path, reason):
    pin = prepare(tmp_path)
    cfg = {"reuse_room_prefix": True, "power_review": pin}
    if reason == "missing":
        del pin["decision"]
    elif reason == "extra":
        pin["another"] = "9"*64
    elif reason == "duplicate":
        pin["utterance_end"] = pin["decision"]
    elif reason == "boolean":
        pin["decision"] = True
    elif reason == "capital":
        pin["decision"] = pin["decision"].upper()
    elif reason == "null":
        cfg["power_review"] = None
    elif reason == "misordered":
        pin["decision"], pin["utterance_end"] = pin["utterance_end"], pin["decision"]
    elif reason == "truncated":
        (tmp_path / "power-utterance_mean.npz").write_bytes(b"truncated")
    elif reason == "module":
        (tmp_path / "home_power_veto.py").rename(tmp_path / "different.py")
    elif reason == "profile":
        del cfg["reuse_room_prefix"]
    with pytest.raises(ValueError):
        worker.power_review(tmp_path, cfg)
