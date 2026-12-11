import json
import sys
from pathlib import Path

import pytest

from test_office_scene_plan import site


@pytest.fixture
def registration(site, tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("The installed employee room uses Windows enrollment")
    root = Path(__file__).resolve().parents[1]
    for folder in ("packaging/office-windows", "scripts", "src", "plugins/office-lamp"):
        monkeypatch.syspath_prepend(str(root / folder))
    import register_office_scene as cli
    from office_scene_plan import prepare

    recipe, status, policy, snapshot = site
    path = tmp_path / "binding.json"
    key = tmp_path / "test-key"
    key.write_bytes(b"test-fixture")
    status["status_key_file"] = str(key)
    writer = {family + suffix: value for family in ("curtain", "channel")
              for suffix, value in (("_web_score_key_file", str(key)), ("_policy_sha256", "e" * 64))}
    path.write_text(json.dumps({**policy, **writer}))
    scene = dict(recipe, description="Synthetic scene")
    monkeypatch.setattr(cli, "current_room", lambda path: (None, {}, {"status": status, "turn": writer}, path.read_bytes()))
    monkeypatch.setattr(cli, "require_private_paths", lambda paths: None)
    monkeypatch.setattr(cli, "check_registration", lambda *args: {"active": True})

    def read(binding, status, recipe):
        plan = prepare(recipe, status, binding, snapshot)
        counts = {}
        for member in plan["members"]:
            prop = member["property"]
            counts[prop] = counts.get(prop, 0) + 1
        return {"fresh_registered_room": True, "scene_revision": plan["revision"], "scene_members": counts}

    monkeypatch.setattr(cli, "probe", read)
    return cli, path, scene


def test_preflight_apply_and_idempotent_reenrollment(registration):
    cli, path, scene = registration
    original = path.read_bytes()
    checked = cli.register(path, scene)
    assert sum(checked["members"].values()) == 15 and not checked["registered"] and original == path.read_bytes()
    saved = cli.register(path, scene, apply=True)
    assert saved["binding_updated"] and saved["device_commands_sent"] == 0
    assert saved["scene_revision"] == checked["scene_revision"]
    snapshot = path.read_bytes()
    repeat = cli.register(path, scene, apply=True)
    assert repeat["registered"] and not repeat["binding_updated"] and path.read_bytes() == snapshot
    renamed = cli.register(path, {**scene, "name": "Updated name"}, apply=True)
    assert renamed["scene_revision"] != saved["scene_revision"]
    assert len(json.loads(path.read_bytes())["registered_scenes"]) == 1


@pytest.mark.parametrize("reason", ["name_collision", "changed_binding", "no_fresh_read", "inactive", "wrong_field_key"])
def test_failed_enrollment_preserves_employee_binding(registration, monkeypatch, reason):
    cli, path, scene = registration
    cli.register(path, scene, apply=True)
    expected = path.read_bytes()
    if reason == "changed_binding":
        expected = json.dumps({**json.loads(expected), "brightness_step_pp": 15}).encode()
        probe = cli.probe

        def external_update(*args):
            path.write_bytes(expected)
            return probe(*args)

        monkeypatch.setattr(cli, "probe", external_update)
    elif reason == "no_fresh_read":
        monkeypatch.setattr(cli, "probe", lambda *args: {"fresh_registered_room": False})
    elif reason == "inactive":
        monkeypatch.setattr(cli, "check_registration", lambda *args: {"active": False})
    elif reason == "wrong_field_key":
        other = path.with_name("another-key")
        other.write_bytes(b"different field key fixture")
        expected = json.dumps({**json.loads(expected), "curtain_web_score_key_file": str(other)}).encode()
        path.write_bytes(expected)
    with pytest.raises(ValueError):
        cli.register(path, {**scene, "id": "second", "name": scene["name"] if reason == "name_collision" else "second"},
                     apply=True)
    assert path.read_bytes() == expected
