"""Inspect the launch contract in a temporary directory. Never run a container."""
import errno
import json
import os
import socket
import stat
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock

import home_decision_worker as worker
import pytest
from home_decision_worker import main, review_flags

HISTORY = "room-v4-" + "0" * 64
SWITCHES = ("batch_group_direction", "defer_lamp_reference", "batch_kelvin_roles")


def test_inspection_never_touches_the_socket(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "os", SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456))
    config = dict(fixture="fixture", inference="inference", image="image", row_id="row")
    (tmp_path / "worker.json").write_text(json.dumps(config), encoding="utf-8")
    wire = tmp_path / "wire"
    wire.mkdir()
    endpoint = wire / "model.sock"
    endpoint.write_bytes(b"leave this file alone")
    argv = worker.build_argv(tmp_path)
    assert argv[:2] == ["docker", "run"]
    assert argv[argv.index("--socket") + 1] == "/wire/model.sock"
    with pytest.raises(RuntimeError, match="unexpected file"):
        worker.remove_stale_socket(endpoint)
    assert endpoint.read_bytes() == b"leave this file alone"


@pytest.mark.parametrize("result", [0, errno.EACCES, errno.EAGAIN, errno.ETIMEDOUT, errno.ECONNREFUSED])
def test_live_ambiguous_or_replaced_socket_is_preserved(monkeypatch, result):
    path = MagicMock()
    path.lstat.side_effect = [SimpleNamespace(st_mode=stat.S_IFSOCK, st_dev=1, st_ino=i) for i in (1, 2)]
    client = MagicMock()
    client.__enter__.return_value.connect_ex.return_value = result
    monkeypatch.setattr(worker, "socket", SimpleNamespace(AF_UNIX=1, SOCK_STREAM=1, socket=lambda *_: client))
    with pytest.raises(RuntimeError, match="changed" if result == errno.ECONNREFUSED else "live"):
        worker.remove_stale_socket(path)
    path.unlink.assert_not_called()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX") or os.name == "nt", reason="Linux worker socket")
def test_worker_only_removes_a_closed_unix_socket(tmp_path):
    endpoint = tmp_path / "model.sock"
    worker.remove_stale_socket(endpoint)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(endpoint))
        listener.listen()
        with pytest.raises(RuntimeError, match="live"):
            worker.remove_stale_socket(endpoint)
        assert endpoint.is_socket()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(1)
            client.connect(str(endpoint))
    worker.remove_stale_socket(endpoint)
    assert not endpoint.exists()


def test_joint_groups_require_resident_paired_roles_and_direction():
    config = dict(room_history_package=HISTORY, batch_group_direction=True, batch_kelvin_roles=True,
                  named_lamp_review=True, batch_named_open=True, joint_named_power=True,
                  joint_scene_purpose=True, scene_intent_adapter=True, curtain_adapter=True, power_review=True,
                  joint_gdn_inputs=True, paired_prefill=True, prefill_graph=True, idle_seconds=0)
    assert "--joint-group-power" not in review_flags(config)
    config["joint_group_power"] = True
    assert review_flags(config).count("--joint-group-power") == 1
    for key in ("paired_prefill", "batch_group_direction", "joint_named_power"):
        with pytest.raises(ValueError):
            review_flags({**config, key: False})
    with pytest.raises(ValueError):
        review_flags(dict(config, joint_group_power=1))
    packed = dict(config, gb10_pointwise=True, gb10_row_norms=True, gb10_causal_conv=True, gb10_packed_columns=True)
    assert "--joint-group-check" not in review_flags(packed)
    fast = dict(packed, joint_group_check=True)
    assert review_flags(fast) == [*review_flags(packed), "--joint-group-check"]
    assert review_flags(dict(fast, reuse_early_layers=True)) == [*review_flags(fast), "--reuse-early-layers"]
    assert review_flags(dict(fast, reuse_early_layers=False)) == review_flags(fast)
    active = dict(fast, reuse_early_layers=True, reuse_staged_layers=True)
    assert review_flags(active) == [*review_flags(fast), "--reuse-early-layers", "--reuse-staged-layers"]
    for field in ("reuse_compact_layers", "reuse_layers_for_hour"):
        assert review_flags({**active, field: True}) == [*review_flags(active), "--" + field.replace("_", "-")]
        assert review_flags({**active, field: False}) == review_flags(active)
        with pytest.raises(ValueError):
            review_flags({**fast, field: True})
        with pytest.raises(ValueError):
            review_flags({**active, field: 1})
    for invalid in ({"reuse_early_layers": False}, {"reuse_staged_layers": 1}):
        with pytest.raises(ValueError):
            review_flags({**active, **invalid})
    with pytest.raises(ValueError):
        review_flags(dict(fast, reuse_early_layers=1))
    with pytest.raises(ValueError):
        review_flags(dict(packed, reuse_early_layers=True))
    staged = dict(fast, joint_staged_family=True)
    assert review_flags(staged) == [*review_flags(fast), "--joint-staged-family"]
    whole = dict(staged, joint_whole_review=True)
    assert review_flags(whole) == [*review_flags(staged), "--joint-whole-review"]
    assert review_flags(dict(whole, joint_whole_review=False)) == review_flags(staged)
    combined = dict(whole, reuse_early_layers=True, reuse_staged_layers=True,
                    reuse_compact_layers=True, reuse_layers_for_hour=True)
    assert review_flags(combined) == [*review_flags(active), "--reuse-compact-layers", "--reuse-layers-for-hour",
                                      "--joint-staged-family", "--joint-whole-review"]
    assert review_flags(dict(combined, reuse_scene_titles=True)) == [*review_flags(combined), "--reuse-scene-titles"]
    assert review_flags(dict(combined, reuse_scene_titles=False)) == review_flags(combined)
    repeated = dict(combined, capture_repeated_layers=True, reuse_scene_titles=True)
    assert review_flags(dict(repeated, joint_first_family_check=True)) == [
        *review_flags(repeated), "--joint-first-family-check"]
    assert review_flags(dict(repeated, joint_first_family_check=False)) == review_flags(repeated)
    with pytest.raises(ValueError, match="booleans"):
        review_flags(dict(repeated, joint_first_family_check=1))
    with pytest.raises(ValueError, match="First family"):
        review_flags(dict(combined, joint_first_family_check=True))
    with pytest.raises(ValueError, match="First family"):
        review_flags(dict(repeated, joint_first_family_check=True, joint_staged_family=False, joint_whole_review=False))
    assert review_flags(dict(repeated, reuse_title_purpose=True)) == [
        *review_flags(repeated), "--reuse-title-purpose"]
    with pytest.raises(ValueError, match="requires scene title"):
        review_flags(dict(combined, reuse_title_purpose=True))
    with pytest.raises(ValueError, match="booleans"):
        review_flags(dict(repeated, reuse_title_purpose=1))
    assert review_flags(dict(repeated, reuse_title_steps=True)) == [
        *review_flags(repeated), "--reuse-title-steps"]
    assert review_flags(dict(repeated, reuse_title_steps=False)) == review_flags(repeated)
    with pytest.raises(ValueError, match="requires scene title"):
        review_flags(dict(combined, reuse_title_steps=True))
    with pytest.raises(ValueError, match="booleans"):
        review_flags(dict(repeated, reuse_title_steps=1))
    assert review_flags(dict(repeated, reuse_sixteen_entries=False)) == review_flags(repeated)
    assert review_flags(dict(repeated, reuse_sixteen_entries=True)) == [
        *review_flags(repeated), "--reuse-sixteen-entries"]
    assert review_flags(dict(repeated, reuse_title_steps=True, reuse_sixteen_entries=True)) == [
        *review_flags(repeated), "--reuse-title-steps", "--reuse-sixteen-entries"]
    with pytest.raises(ValueError, match="compact"):
        review_flags(dict(active, reuse_sixteen_entries=True))
    with pytest.raises(ValueError, match="booleans"):
        review_flags(dict(repeated, reuse_sixteen_entries=1))
    assert review_flags(dict(repeated, stage_group_purpose=True)) == [
        *review_flags(repeated), "--stage-group-purpose"]
    with pytest.raises(ValueError, match="Group purpose"):
        review_flags(dict(combined, stage_group_purpose=True))
    with pytest.raises(ValueError, match="booleans"):
        review_flags(dict(repeated, stage_group_purpose=1))
    with pytest.raises(ValueError, match="compact layers"):
        review_flags(dict(whole, reuse_scene_titles=True))
    with pytest.raises(ValueError, match="booleans"):
        review_flags(dict(combined, reuse_scene_titles=1))
    extended = dict(combined, reuse_layers_for_hour=False, reuse_layers_for_eight_hours=True)
    assert review_flags(extended) == [*review_flags(active), "--reuse-compact-layers", "--reuse-layers-for-eight-hours",
                                      "--joint-staged-family", "--joint-whole-review"]
    assert review_flags(dict(combined, reuse_layers_for_eight_hours=False)) == review_flags(combined)
    assert review_flags(dict(extended, capture_repeated_layers=True)) == [
        *review_flags(extended)[:-2], "--capture-repeated-layers", "--joint-staged-family", "--joint-whole-review"]
    assert review_flags(dict(extended, capture_repeated_layers=False)) == review_flags(extended)
    for bad in (dict(fast, capture_repeated_layers=True), dict(extended, capture_repeated_layers=1)):
        with pytest.raises(ValueError):
            review_flags(bad)
    for bad in ({"reuse_layers_for_hour": True}, {"reuse_compact_layers": False},
                {"reuse_staged_layers": False}, {"reuse_layers_for_eight_hours": 1}):
        with pytest.raises(ValueError):
            review_flags({**extended, **bad})
    for bad in ({"joint_whole_review": 1}, {"joint_staged_family": False}):
        with pytest.raises(ValueError):
            review_flags({**whole, **bad})
    for bad in ({"joint_staged_family": 1}, {"joint_group_check": False}):
        with pytest.raises(ValueError):
            review_flags({**staged, **bad})
    for bad in ({"joint_group_power": False}, {"gb10_packed_columns": False}, {"joint_group_check": 1}):
        with pytest.raises(ValueError):
            review_flags({**fast, **bad})


@pytest.mark.parametrize("values", list(product((False, True), repeat=3)))
def test_review_switches_are_independent(values):
    config = dict(zip(SWITCHES, values, strict=True), room_history_package=HISTORY)
    expected = [flag for flag, enabled in zip(
        ["--batch-group-direction", "--defer-lamp-reference", "--batch-kelvin-roles"], values, strict=True
    ) if enabled]
    assert review_flags(config) == expected


def test_no_profile_changes_for_existing_installations():
    assert review_flags({}) == []
    assert review_flags({"defer_group_reference": False}) == []
    assert review_flags({"defer_group_reference": True}) == ["--batch-group-direction", "--defer-lamp-reference"]


def test_launch_diff_only_changes_the_selected_arguments(tmp_path, monkeypatch):
    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda name, args: calls.append((name, args)))
    monkeypatch.setitem(main.__globals__, "os", env)
    monkeypatch.setitem(main.__globals__, "__file__", str(tmp_path / "worker.py"))
    profile = dict(fixture="fixture", inference="inference", image="image-digest", row_id="row",
                   room_history_package=HISTORY, curtain_adapter="intent", member_adapter="member",
                   score_room_reads_together=True, scene_intent_adapter="scenes", room_selection=True)
    for options in [dict(defer_group_reference=True),
                    dict(batch_group_direction=True, defer_lamp_reference=False, batch_kelvin_roles=True)]:
        (tmp_path / "worker.json").write_text(json.dumps({**profile, **options}), encoding="utf-8")
        main()
    (name, old), (other, new) = calls
    assert name == other == "docker"
    assert old.count("--defer-lamp-reference") == 1
    assert new == ["--batch-kelvin-roles" if flag == "--defer-lamp-reference" else flag for flag in old]
    assert all(flag in new for flag in (
        "--network=none", "--score-request-purpose", "--relation-members", "--review-room-adjustments",
        "--batch-group-direction", "--score-room-reads-together", "--scene-intent-adapter"
    ))


@pytest.mark.parametrize("bad", [
    {"defer_group_reference": True, "batch_kelvin_roles": False, "room_history_package": HISTORY},
    {"batch_kelvin_roles": True}, {"room_history_package": HISTORY, "defer_lamp_reference": "no"},
    {"room_history_package": HISTORY, "batch_group_direction": 1},
])
def test_reject_ambiguous_or_incompatible_options(bad):
    with pytest.raises(ValueError):
        review_flags(bad)


@pytest.mark.parametrize("missing", ["room_selection", "prefill_graph", "choice_readout", "last_token_readout",
                                     "room_history_package", "non_boolean"])
def test_prefix_requires_the_verified_profile(tmp_path, monkeypatch, missing):
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda *_: pytest.fail("launched"))
    monkeypatch.setitem(main.__globals__, "os", env)
    monkeypatch.setitem(main.__globals__, "__file__", str(tmp_path / "worker.py"))
    config = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                  room_history_package=HISTORY, curtain_adapter="intent", member_adapter="member",
                  room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True,
                  reuse_room_prefix=True)
    if missing == "non_boolean":
        config["reuse_room_prefix"] = "true"
    else:
        del config[missing]
    (tmp_path / "worker.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="prefix"):
        main()


def test_prefix_profile_adds_only_two_read_only_modules_and_argument(tmp_path, monkeypatch):
    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda _, args: calls.append(args))
    monkeypatch.setitem(main.__globals__, "os", env)
    monkeypatch.setitem(main.__globals__, "__file__", str(tmp_path / "worker.py"))
    profile = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                   room_history_package=HISTORY, curtain_adapter="intent", member_adapter="member",
                   room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True)
    for options in [{}, {"reuse_room_prefix": False}, {"reuse_room_prefix": True}]:
        (tmp_path / "worker.json").write_text(json.dumps({**profile, **options}), encoding="utf-8")
        main()
    original, disabled, accelerated = calls
    assert disabled == original
    remainder = accelerated.copy()
    remainder.remove("--reuse-room-prefix")
    for module in ["compare_room_prefix.py", "home_room_request_purpose.py"]:
        mount = f"type=bind,src={tmp_path / module},dst=/app/{module},readonly"
        index = remainder.index(mount)
        assert remainder[index - 1] == "--mount"
        del remainder[index - 1:index + 1]
    assert remainder == original


def test_scene_context_mounts_are_optional_read_only_and_pinned(tmp_path, monkeypatch):
    import hashlib

    from home_decision_worker import POWER_MODULES, POWER_VIEWS, SCENE_CONTEXT_FILES

    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda _, args: calls.append(args))
    monkeypatch.setitem(main.__globals__, "os", env)
    monkeypatch.setitem(main.__globals__, "__file__", str(tmp_path / "worker.py"))

    def save(name):
        raw = name.encode()
        (tmp_path / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    for mod in POWER_MODULES:
        save(mod)
    config = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                  room_history_package=HISTORY, curtain_adapter="intent", member_adapter="member",
                  room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True,
                  reuse_room_prefix=True, scene_intent_adapter="scenes",
                  power_review={key: save(f"power-{key}.npz") for key in POWER_VIEWS})
    pins = {key: save(key) for key in SCENE_CONTEXT_FILES}
    for extra in [{}, {"scene_context": pins}]:
        (tmp_path / "worker.json").write_text(json.dumps({**config, **extra}), encoding="utf-8")
        main()
    base, updated = calls
    assert updated[-4:] == ["--scene-context", "/app/scene-context.npz",
                            "--scene-context-sha256", pins["scene-context.npz"]]
    remainder = updated[:-4]
    for name in SCENE_CONTEXT_FILES:
        index = remainder.index(f"type=bind,src={tmp_path / name},dst=/app/{name},readonly")
        assert remainder[index - 1] == "--mount"
        del remainder[index - 1:index + 1]
    assert remainder == base

    for key in SCENE_CONTEXT_FILES:
        for broken in ({k: v for k, v in pins.items() if k != key}, {**pins, key: "0" * 64}):
            (tmp_path / "worker.json").write_text(json.dumps(dict(config, scene_context=broken)), encoding="utf-8")
            with pytest.raises(ValueError, match="scene context"):
                main()
    assert len(calls) == 2


@pytest.mark.parametrize("key", ["scene_intent_adapter", "room_history_package", "reuse_room_prefix", "power_review"])
def test_scene_review_requires_existing_profile(tmp_path, key):
    from home_decision_worker import scene_review

    cfg = dict(room_history_package=HISTORY, scene_intent_adapter="scene", reuse_room_prefix=True,
               power_review={"active": True}, scene_context={})
    del cfg[key]
    with pytest.raises(ValueError, match="requires"):
        scene_review(tmp_path, cfg)
