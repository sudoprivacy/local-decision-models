"""Bind a site-authored scene to the installed employee room and its current gateway members."""

import argparse
import hmac
import json
from pathlib import Path

from activate_office_named_lamps import current_room, site
from check_office_room_read import check_registration, probe
from office_scene_plan import DEFAULT_CONTACT_WIDTH, catalog, check_contact_writer, direct_approval_key
from provision_office_lamp_credentials import require_private_paths


def register(binding_path, scene, *, apply=False, direct=None):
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
    if any(step.get("max_parallel_nodes", 0) > DEFAULT_CONTACT_WIDTH for step in recipe["steps"]):
        check_contact_writer(binding)
    entry = {**scene, "revision": measured["scene_revision"]}
    motor_record = None
    for prop, family in (("position_percent", "curtain"), ("channel_power", "channel")):
        if prop not in measured["scene_members"]:
            continue
        digest, key = family + "_policy_sha256", family + "_web_score_key_file"
        if (family == "curtain" and not turn.get(key) and not binding.get(key)
                and turn.get(digest) and binding.get(digest) == turn[digest]):
            from site_scene_curtain import registration, registration_path
            motor_record = registration(binding_path, turn, status, entry)
            motor_file = registration_path(turn, entry["id"], entry["revision"])
            continue
        if not turn.get(digest) or binding.get(digest) != turn[digest] or not turn.get(key) or not binding.get(key):
            raise ValueError("Scene member lacks a matching signed field-control registration")
        keys = [Path(binding[key]), Path(turn[key])]
        require_private_paths(keys)
        if not hmac.compare_digest(keys[0].read_bytes().strip(), keys[1].read_bytes().strip()):
            raise ValueError("The site writer and employee use different signing keys")
    entries = list(binding.get("registered_scenes", []))
    catalog(binding)
    for i, old in enumerate(entries):
        if old["id"] == entry["id"]:
            entries[i] = entry
            break
    else:
        entries.append(entry)
    updated = {**binding, "registered_scenes": entries}
    grants = dict(binding.get("direct_scene_approvals", {}))
    if direct is True:
        grants[entry["id"]] = direct_approval_key(binding, entry["id"], entry["revision"], entry["description"])
    elif direct is False or entry["id"] in grants and grants[entry["id"]] != direct_approval_key(
            binding, entry["id"], entry["revision"], entry["description"]):
        grants.pop(entry["id"], None)
    if grants:
        updated["direct_scene_approvals"] = grants
    else:
        updated.pop("direct_scene_approvals", None)
    revision = catalog(updated)["revision"]
    if binding_path.read_bytes() != original:
        raise ValueError("Employee binding changed during registration")
    changed = updated != binding
    motor_ready = True
    if motor_record is not None:
        encoded = json.dumps(motor_record, sort_keys=True).encode()
        motor_ready = motor_file.exists()
        if motor_ready:
            require_private_paths([motor_file])
            if motor_file.read_bytes() != encoded:
                raise ValueError("Different motor or employee in the persisted field scene")
        elif apply:
            site.write_immutable(motor_file, encoded)
            require_private_paths([motor_file])
    if apply and changed:
        site.store(binding_path, updated)
    return {"registered": bool(apply or (not changed and motor_ready)), "binding_updated": bool(apply and changed),
            "field_registration_created": bool(apply and not motor_ready),
            "direct_execution": entry["id"] in grants, "catalog_revision": revision, "scene_revision": entry["revision"],
            "members": measured["scene_members"], "curtain_scoring": "site" if motor_record is not None else (
                "employee" if "position_percent" in measured["scene_members"] else None), "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    scenes = parser.add_mutually_exclusive_group(required=True)
    scenes.add_argument("--scene-file", type=Path, help="Private site-authored scene JSON")
    scenes.add_argument("--registered-id", help="Use the scene already installed in this employee binding")
    parser.add_argument("--direct", action=argparse.BooleanOptionalAction, default=None,
                        help="Approve this revision for direct employee requests, or require confirmation again")
    parser.add_argument("--apply", action="store_true", help="Publish this revision to the employee binding")
    args = parser.parse_args()
    with site.installation_lock():
        if args.scene_file:
            scene = json.loads(args.scene_file.read_text(encoding="utf-8-sig"))
        else:
            binding = json.loads(args.binding.read_bytes())
            catalog(binding)
            matches = [s for s in binding["registered_scenes"] if s["id"] == args.registered_id]
            if len(matches) != 1:
                parser.error("No matching registered scene")
            scene = {k: matches[0][k] for k in ("id", "name", "description", "steps")}
        print(json.dumps(register(args.binding.absolute(), scene, apply=args.apply, direct=args.direct)))


if __name__ == "__main__":
    main()
