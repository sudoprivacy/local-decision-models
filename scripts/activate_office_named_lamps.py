"""Activate previously commissioned lamps in the current native MossWork room."""

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path

import office_site as site
from enroll_office_lamp import extra_lamp_targets
from provision_office_lamp_credentials import require_private_paths


def current_room(binding_path):
    pointer = site.DATA / "enrolled.json"
    folder = site.DATA / "read-profile"
    require_private_paths([site.DATA, folder, pointer, binding_path.parent, binding_path])
    current = Path(json.loads(pointer.read_bytes())["profile"])
    if current.parent != folder or current.resolve(strict=True) != current:
        raise ValueError("Expected the currently installed private site profile")
    require_private_paths([current])
    profile = json.loads(current.read_bytes())
    configs = site.validated_configs(current)
    status, turn = configs["status"], configs.get("turn", {})
    if turn.get("grant_mode") != "repeatable" or not turn.get("web_score_key_file"):
        raise ValueError("Enroll the employee for signed repeatable lamp control first")
    for kind, config in configs.items():
        actual = site.DATA / (kind + ".json")
        require_private_paths([actual])
        if json.loads(actual.read_bytes()) != config:
            raise ValueError("The running site configuration differs from its enrollment")

    binding_bytes = binding_path.read_bytes()
    binding = json.loads(binding_bytes)
    if (binding.get("actor") != status["actor"] or binding.get("thread") != status["thread"]
            or binding.get("room_advice") is not True or binding.get("room_lamp_control") is not True
            or binding.get("host") not in ("127.0.0.1", "localhost")
            or binding.get("port") != turn["port"]):
        raise ValueError("Select the existing native employee room with registered lamp control")
    scorer = Path(binding["web_score_key_file"])
    require_private_paths([scorer])
    if (not hmac.compare_digest(scorer.read_bytes().strip(), Path(turn["web_score_key_file"]).read_bytes().strip())
            or not hmac.compare_digest(binding["service_key"].encode(), Path(turn["web_key_file"]).read_bytes().strip())):
        raise ValueError("The employee room credentials differ from the current site")
    return current, profile, configs, binding_bytes


def activate(binding_path, *, batch_control=False):
    current, profile, configs, binding_bytes = current_room(binding_path)
    folder = current.parent
    status = configs["status"]
    binding = json.loads(binding_bytes)
    control = profile["control"]
    labels = [row["label"] for row in status.get("read_nodes", [])
              if row["product_type"] == 3 and row["room_id"] == status["room_id"] and row["node_id"] != status["node_id"]]
    targets = extra_lamp_targets(status, {"additional_lamps": labels})
    root = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels" / "single-lamp" / "targets"
    approved = []
    for label, (handle, _) in targets.items():
        try:
            (root / handle / "policy.private.json").stat()
        except FileNotFoundError:
            continue
        approved.append(label)
    if not set(control.get("additional_lamps", [])).issubset(approved):
        raise ValueError("A previously active lamp is missing its enrollment or policy")
    if not approved:
        return {"active_named_lamps": 0, "pending": len(targets), "device_commands_sent": 0}

    candidate = current
    if set(control.get("additional_lamps", [])) != set(approved):
        updated_control = {**control, "additional_lamps": approved}
        if profile.get("grant_lifetime") == "until_revoked":
            updated_control["approval_parent_sha256"] = configs["turn"]["approval_digest"]
        raw = json.dumps({**profile, "control": updated_control}, sort_keys=True).encode()
        candidate = folder / ("room-lamps-" + hashlib.sha256(raw).hexdigest() + ".json")
        site.write_immutable(candidate, raw)
        require_private_paths([candidate])
        # Validates every administrator-issued policy, owner digest and field CLI target selector.
        site.validated_configs(candidate)
    if candidate != current:
        site.stop(site.PORTS)
    try:
        site.start(candidate)
        if binding_path.read_bytes() != binding_bytes:
            raise ValueError("The employee room binding changed during activation")
        updated = {**binding, "room_named_lamp_control": True}
        if batch_control:
            updated["room_batch_control"] = True
        if updated != binding:
            site.store(binding_path, updated)
    except Exception:
        if candidate != current:
            site.stop(site.PORTS)
            site.start(current)
        raise
    return {"active_named_lamps": len(approved), "pending": len(targets) - len(approved), "device_commands_sent": 0}


def set_direct_power(binding_path, enabled):
    """Change only the standing approval for the room's already commissioned lamps."""
    _, profile, configs, original = current_room(binding_path)
    binding = json.loads(original)
    updated = binding.copy()
    if enabled:
        from room_batch import primary_lamp_reference

        if (binding.get("room_batch_control") is not True or binding.get("room_named_lamp_control") is not True
                or binding.get("legacy_field_transport") is True):
            raise ValueError("Enable signed native group lamp power for this employee first")
        status, turn = configs["status"], configs["turn"]
        targets = extra_lamp_targets(status, profile["control"])
        if not targets or dict(targets.values()) != turn.get("additional_lamps"):
            raise ValueError("Commissioned lamp targets differ from the running writer")
        primary, = [r for r in status["read_nodes"] if r["room_id"] == status["room_id"]
                    and r["node_id"] == status["node_id"] and r["product_type"] == 3]
        lamps = {label: handle for label, (handle, _) in targets.items()}
        if primary["label"] in lamps:
            raise ValueError("Ambiguous primary lamp")
        lamps[primary["label"]] = primary_lamp_reference(binding, status)
        updated["direct_group_power"] = {"actor": binding["actor"], "thread": binding["thread"], "lamps": lamps}
    else:
        updated.pop("direct_group_power", None)
    if binding_path.read_bytes() != original:
        raise ValueError("Employee binding changed during registration")
    if updated != binding:
        site.store(binding_path, updated)
    return {"direct_lamps": len(updated.get("direct_group_power", {}).get("lamps", {})), "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True, help="The native employee room's existing binding file")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--direct-power", action=argparse.BooleanOptionalAction, default=None,
                       help="Allow or revoke immediate power changes for groups of already commissioned lamps")
    modes.add_argument("--batch-control", action="store_true",
                        help="Enable model-selected groups with per-target enrollment and employee confirmation")
    args = parser.parse_args()
    with site.installation_lock():
        path = args.binding.absolute()
        result = (activate(path, batch_control=args.batch_control) if args.direct_power is None
                  else set_direct_power(path, args.direct_power))
        print(json.dumps(result))


if __name__ == "__main__":
    main()
