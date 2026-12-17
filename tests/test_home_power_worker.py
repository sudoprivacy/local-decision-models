"""Verify staged classifier launch without running a model or accessing the gateway."""
import hashlib
import json
from types import SimpleNamespace

import home_decision_worker as worker
import pytest


def prepare(root):
    for name in worker.POWER_MODULES:
        (root / name).write_text("# test module", encoding="utf-8")
    pinned = {}
    for view in reversed(worker.POWER_VIEWS):
        payload = ("dummy-" + view).encode()
        (root / f"power-{view}.npz").write_bytes(payload)
        pinned[view] = hashlib.sha256(payload).hexdigest()
    return pinned


def task_profile(root, names):
    profile = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                   room_history_package="room-v4-" + "0"*64, curtain_adapter="intent", member_adapter="member",
                   room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True,
                   reuse_room_prefix=True, batch_group_direction=True, power_review=prepare(root))
    for module in worker.TASK_MODULES + (worker.CHANNEL_MODULES if "channel_review" in names else ()):
        (root / module).write_text("# test module", encoding="utf-8")
    for name in names:
        profile[name] = {}
        for view in reversed(worker.POWER_VIEWS):
            path = root / f"{name.replace('_', '-')}-{view}.npz"
            data = path.name.encode()
            path.write_bytes(data)
            profile[name][view] = hashlib.sha256(data).hexdigest()
    return profile


@pytest.mark.parametrize("names", [("channel_review",), ("lamp_task_veto",), ("lamp_task_veto", "channel_review")])
def test_task_review_mounts_only_the_selected_modules_and_pinned_files(tmp_path, monkeypatch, names):
    profile = task_profile(tmp_path, names)
    baseline = {k: v for k, v in profile.items() if k not in names}
    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda _, args: calls.append(args))
    monkeypatch.setattr(worker, "os", env)
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    for config in (baseline, profile):
        (tmp_path / "worker.json").write_text(json.dumps(config), encoding="utf-8")
        worker.main()
    old, current = calls
    modules = list(worker.TASK_MODULES)
    if "channel_review" in names:
        modules.extend(worker.CHANNEL_MODULES)
    for name in names:
        flag = name.replace("_", "-")
        paths = [f"{flag}-{k}.npz" for k in worker.POWER_VIEWS]
        modules.extend(paths)
        start = current.index(f"--{flag}")
        assert current[start:start + 8] == [f"--{flag}", *(f"/app/{p}" for p in paths), f"--{flag}-sha256",
                                            *(profile[name][k] for k in worker.POWER_VIEWS)]
        del current[start:start + 8]
    for module in modules:
        index = current.index(f"type=bind,src={tmp_path / module},dst=/app/{module},readonly")
        assert current[index - 1] == "--mount"
        del current[index - 1:index + 1]
    assert current == old


@pytest.mark.parametrize("fault", ["missing", "invalid", "swapped", "shared", "changed", "module", "power"])
def test_invalid_task_config_fails_before_touching_model_socket(tmp_path, monkeypatch, fault):
    profile = task_profile(tmp_path, ("channel_review", "lamp_task_veto"))
    views = profile["lamp_task_veto"]
    if fault == "missing":
        del views["utterance_end"]
    elif fault == "invalid":
        profile["channel_review"] = True
    elif fault == "swapped":
        views["utterance_mean"], views["decision"] = views["decision"], views["utterance_mean"]
    elif fault == "shared":
        (tmp_path / "lamp-task-veto-decision.npz").write_bytes((tmp_path / "channel-review-decision.npz").read_bytes())
        views["decision"] = profile["channel_review"]["decision"]
    elif fault == "changed":
        (tmp_path / "channel-review-utterance_mean.npz").write_bytes(b"other")
    elif fault == "module":
        (tmp_path / "home_missed_contact_probe.py").rename(tmp_path / "other.py")
    elif fault == "power":
        del profile["power_review"]
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    (tmp_path / "worker.json").write_text(json.dumps(profile), encoding="utf-8")
    socket = tmp_path / "wire" / "model.sock"
    socket.parent.mkdir()
    socket.write_bytes(b"untouched")
    with pytest.raises(ValueError, match="[Tt]ask review"):
        worker.main()
    assert socket.read_bytes() == b"untouched"


@pytest.mark.parametrize("enabled", [True, False, None])
def test_direction_review_is_opt_in_and_keeps_mounts_and_existing_checks(tmp_path, monkeypatch, enabled):
    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda _, args: calls.append(args))
    monkeypatch.setattr(worker, "os", env)
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    profile = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                   room_history_package="room-v4-" + "0"*64, curtain_adapter="intent", member_adapter="member",
                   room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True,
                   reuse_room_prefix=True, batch_group_direction=True, power_review=prepare(tmp_path))
    config = tmp_path / "worker.json"
    config.write_text(json.dumps(profile), encoding="utf-8")
    worker.main()
    config.write_text(json.dumps({**profile, "review_unclear_lamp_direction": enabled}), encoding="utf-8")
    if enabled is None:
        with pytest.raises(ValueError, match="boolean"):
            worker.main()
        assert len(calls) == 1
        return
    worker.main()
    old, new = calls
    flag = "--review-unclear-lamp-direction"
    assert flag not in old and new.count(flag) == int(enabled)
    assert [arg for arg in new if arg != flag] == old


@pytest.mark.parametrize("missing", ["batch_group_direction", "power_review"])
def test_direction_review_needs_the_pinned_profile_before_launch(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    profile = dict(fixture="fixture", inference="inference", room_history_package="room-v4-" + "0"*64,
                   curtain_adapter="intent", member_adapter="member", room_selection=True, choice_readout=True,
                   last_token_readout=True, prefill_graph=True, reuse_room_prefix=True, batch_group_direction=True,
                   power_review=prepare(tmp_path), review_unclear_lamp_direction=True)
    del profile[missing]
    (tmp_path / "worker.json").write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="Direction review requires"):
        worker.main()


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
