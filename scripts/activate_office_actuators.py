"""Stage and activate reviewed curtain and contact controls in an existing employee room."""

import argparse
import ctypes
import hashlib
import json
import os
import secrets
from pathlib import Path

import office_site as site
from activate_office_named_lamps import current_room
from provision_office_lamp_credentials import credential_paths, provision, require_private_paths, service_credential_names


def stage(binding_path, curtain_score=None, channel_score=None, property_score=None):
    if not any((curtain_score, channel_score, property_score)):
        raise ValueError("Select a device family scoring file")
    current, profile, configs, _ = current_room(binding_path)
    if profile.get("grant_lifetime") == "until_revoked":
        raise ValueError("Use a current finite employee actuator window")
    doc = dict(profile)
    shared = profile["control"]
    for name, score, transport in (
        ("curtain_control", curtain_score, ("web_key_file", "model_key_file", "owner_token_file")),
        ("channel_control", channel_score, ("web_key_file",)),
        ("property_control", property_score, ("web_key_file",)),
    ):
        if score is None:
            continue
        section = {**{key: shared[key] for key in transport}, "web_score_key_file": score}
        if name in doc and doc[name] != section:
            raise ValueError("An active device family uses different settings")
        doc[name] = section
    folder = current.parent
    paths = credential_paths(doc, configs["status"], folder)
    require_private_paths([path for path in paths if os.path.lexists(path)])
    raw = json.dumps(doc, sort_keys=True).encode()
    candidate = current
    if doc != profile:
        candidate = folder / ("room-actuators-" + hashlib.sha256(raw).hexdigest() + ".json")
        if os.path.lexists(candidate):
            require_private_paths([candidate])
        site.write_immutable(candidate, raw)
    delivery = {"profile_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()}
    for key, filename in service_credential_names(doc).items():
        path = folder / filename
        if path.exists():
            delivery[key] = path.read_bytes().strip().decode("ascii")
        elif filename in (curtain_score, channel_score, property_score):
            delivery[key] = secrets.token_urlsafe(48)
        else:
            raise ValueError("The original service credential is missing")
    result = provision(site.DATA, candidate, delivery)
    return {**result, "profile": str(candidate)}


def property_metadata(turn):
    from site_property_turn import property_policy

    properties = property_policy(turn)["properties"]
    return {
        "room_property_receipts": True,
        "lamp_kelvin_choices": {
            row["label"]: "device_range" if row.get("use_device_range") else sorted(row["values"])
            for row in properties if row["property"] == "color_temperature_kelvin"
        },
    }


def sync_properties(binding_path):
    _, profile, configs, binding_bytes = current_room(binding_path)
    binding = json.loads(binding_bytes)
    turn = configs["turn"]
    if (not profile.get("property_control") or binding.get("property_control") is not True
            or binding.get("property_policy_sha256") != turn["property_policy_sha256"]
            or binding.get("property_web_score_key_file") != turn["property_web_score_key_file"]):
        raise ValueError("The employee binding must already use the active property grant")
    updated = {**binding, **property_metadata(turn)}
    if binding_path.read_bytes() != binding_bytes:
        raise ValueError("The employee binding changed during property synchronization")
    if updated != binding:
        site.store(binding_path, updated)
    return {"updated": updated != binding, "kelvin_lamps": len(updated["lamp_kelvin_choices"]),
            "device_commands_sent": 0}


def activate(binding_path, candidate):
    current, active, previous, binding_bytes = current_room(binding_path)
    if candidate.parent != current.parent or candidate.resolve(strict=True) != candidate:
        raise ValueError("Use the staged profile in the current site's private profile folder")
    require_private_paths([candidate])
    pending = json.loads(candidate.read_bytes())
    families = {"curtain_control": "curtain", "channel_control": "channel", "property_control": "property"}
    # Only a reviewed, administrator-issued child of the current exact grant may
    # change the property revision in an otherwise identical employee profile.
    comparison = pending
    if ("property_control" in active and "property_control" in pending
            and pending["property_control"] != active["property_control"]):
        from site_property_turn import revision_path

        control = pending["property_control"]
        revision = control.get("amendment_sha256")
        if control != {**active["property_control"], "amendment_sha256": revision}:
            raise ValueError("Property activation must preserve the registered credentials")
        base = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels/properties/policy.private.json"
        issued = revision_path(base, revision)
        require_private_paths([issued])
        raw = issued.read_bytes()
        record = json.loads(raw)
        if (hashlib.sha256(raw).hexdigest() != revision
                or record["previous_sha256"] != previous["turn"]["property_policy_sha256"]
                or record["profile_sha256"] != hashlib.sha256(current.read_bytes()).hexdigest()):
            raise ValueError("The property amendment has a different parent")
        comparison = {**pending, "property_control": active["property_control"]}
        if comparison != active:
            raise ValueError("A property amendment must preserve the rest of the employee profile")
    if (not families.keys() & pending.keys() or not active.keys() <= pending.keys()
            or any(comparison[k] != v for k, v in active.items()) or set(pending) - set(active) - families.keys()):
        raise ValueError("Activation can only add device families to the current employee profile")
    configs = site.validated_configs(candidate)
    turn = configs["turn"]
    previous_binding = json.loads(binding_bytes)
    binding = dict(previous_binding)
    for section, family in families.items():
        if section in pending:
            binding[section] = True
            policy_key = family + "_policy_sha256"
            binding[policy_key] = turn[policy_key]
            if family == "curtain":
                from site_curtain_turn import curtain_policy

                binding["curtain_positions"] = sorted(set(curtain_policy(turn)["positions"]))
                binding["curtain_raw_request"] = True
            if family == "channel":
                from site_channel_turn import channel_policy

                contacts = channel_policy(turn)["contacts"]
                binding["room_batch_contacts"] = [[r["label"], r["channel"]] for r in contacts]
            if family == "property":
                binding.update(property_metadata(turn))
            score_key = family + "_web_score_key_file"
            if family == "curtain" and "web_score_key_file" not in pending[section]:
                # A site-scored curtain calls the registered model from the field service.
                if score_key in binding:
                    raise ValueError("The employee room still references a different curtain scoring mode")
            else:
                binding[score_key] = turn[score_key]
    if "curtain_control" not in pending:
        binding.pop("curtain_positions", None)
        binding.pop("curtain_raw_request", None)
    changed = [kind for kind, config in configs.items() if previous.get(kind) != config]
    # A package upgrade can leave the previous Python worker running with an
    # identical enrollment. Load the new handler before advertising its route.
    if binding.get("curtain_raw_request") and not previous_binding.get("curtain_raw_request") and "turn" not in changed:
        changed.append("turn")
    try:
        if changed:
            site.stop(changed)
        site.start(candidate)
        if binding_path.read_bytes() != binding_bytes:
            raise ValueError("The employee binding changed during activation")
        if binding != previous_binding:
            site.store(binding_path, binding)
    except Exception:
        if candidate != current or changed:
            if changed:
                site.stop(changed)
            site.start(current)
        raise
    return {**({"properties_enabled": True} if binding.get("property_control") is True else {}),
            "curtain_enabled": binding.get("curtain_control") is True,
            "contacts_enabled": binding.get("channel_control") is True, "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", required=True, type=Path)
    phases = parser.add_subparsers(dest="phase", required=True)
    prepare = phases.add_parser("stage")
    prepare.add_argument("--curtain-score-file")
    prepare.add_argument("--channel-score-file")
    prepare.add_argument("--property-score-file")
    phases.add_parser("activate").add_argument("--profile", required=True, type=Path)
    phases.add_parser("sync-properties", help="Refresh model metadata from the active property grant")
    args = parser.parse_args()
    if os.name != "nt" or ctypes.windll.shell32.IsUserAnAdmin():
        raise PermissionError("Use the ordinary Windows identity that runs the employee room")
    with site.installation_lock():
        binding = args.binding.absolute()
        if args.phase == "stage":
            return stage(binding, args.curtain_score_file, args.channel_score_file, args.property_score_file)
        if args.phase == "sync-properties":
            return sync_properties(binding)
        return activate(binding, args.profile.absolute())


if __name__ == "__main__":
    print(json.dumps(main()))
