"""Inspect the launch contract in a temporary directory. Never run a container."""
import json
from itertools import product
from types import SimpleNamespace

import pytest
from home_decision_worker import main, review_flags

HISTORY = "room-v4-" + "0" * 64
SWITCHES = ("batch_group_direction", "defer_lamp_reference", "batch_kelvin_roles")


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
