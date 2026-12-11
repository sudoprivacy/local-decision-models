"""Bind a site-authored scene to the installed employee room and its current gateway members."""

import argparse
import hmac
import json
from pathlib import Path

from activate_office_named_lamps import current_room, site
from check_office_room_read import check_registration, probe
from office_scene_plan import catalog
from provision_office_lamp_credentials import require_private_paths


def register(binding_path, scene, *, apply=False):
    if not isinstance(scene, dict) or set(scene) != {"id", "name", "description", "steps"}:
        raise ValueError("Expected a named and described scene with device goals")
    _, profile, configs, original = current_room(binding_path)
    binding = json.loads(original)
    status = configs["status"]
    checks = check_registration(profile, status, binding, Path(status["status_key_file"]).read_bytes().strip())
    if not all(checks.values()) or binding.get("legacy_field_transport") is True:
        raise ValueError("The employee room and the active site registration must match")
    recipe = {key: scene[key] for key in ("id", "name", "steps")}
    measured = probe(binding, status, recipe)
    if not measured["fresh_registered_room"] or not measured.get("scene_revision"):
        raise ValueError("No fresh read from the registered gateway")
    turn = configs["turn"]
    for prop, family in (("position_percent", "curtain"), ("channel_power", "channel")):
        if prop not in measured["scene_members"]:
            continue
        digest, key = family + "_policy_sha256", family + "_web_score_key_file"
        if not turn.get(digest) or binding.get(digest) != turn[digest] or not turn.get(key) or not binding.get(key):
            raise ValueError("Scene member lacks a matching signed field-control registration")
        keys = [Path(binding[key]), Path(turn[key])]
        require_private_paths(keys)
        if not hmac.compare_digest(keys[0].read_bytes().strip(), keys[1].read_bytes().strip()):
            raise ValueError("The site writer and employee use different signing keys")
    entry = {**scene, "revision": measured["scene_revision"]}
    entries = list(binding.get("registered_scenes", []))
    catalog(binding)
    for i, old in enumerate(entries):
        if old["id"] == entry["id"]:
            entries[i] = entry
            break
    else:
        entries.append(entry)
    updated = {**binding, "registered_scenes": entries}
    revision = catalog(updated)["revision"]
    if binding_path.read_bytes() != original:
        raise ValueError("Employee binding changed during registration")
    changed = updated != binding
    if apply and changed:
        site.store(binding_path, updated)
    return {"registered": bool(apply or not changed), "binding_updated": bool(apply and changed),
            "catalog_revision": revision, "scene_revision": entry["revision"],
            "members": measured["scene_members"], "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--scene-file", type=Path, required=True, help="Private site-authored scene JSON")
    parser.add_argument("--apply", action="store_true", help="Publish this revision to the employee binding")
    args = parser.parse_args()
    scene = json.loads(args.scene_file.read_text(encoding="utf-8-sig"))
    with site.installation_lock():
        print(json.dumps(register(args.binding.absolute(), scene, apply=args.apply)))


if __name__ == "__main__":
    main()
