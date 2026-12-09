"""Enable typed properties of devices already commissioned for this employee room."""
import hashlib
import json
from pathlib import Path

import office_site as site
from activate_office_named_lamps import current_room
from enable_office_contacts import enrollment_cli
from enroll_office_actuators import live_catalog
from enroll_office_lamp import save_once
from provision_office_lamp_credentials import require_private_paths
from site_channel_turn import channel_policy
from site_lamp_status import registered_gateway_reader
from site_property_turn import property_policy_path, validate_property_policy


def commissioned_properties(catalog, lamps, contacts):
    """Only devices with a verified independent control path inherit the room grant."""
    ids = {(r["node_id"], r["room_id"], r["product_type"]) for r in lamps}
    channels = {(r["node_id"], r["room_id"], r["product_type"]): r for r in contacts}
    rows = []
    for row in catalog:
        identity = row["node_id"], row["room_id"], row["product_type"]
        if row["product_type"] == 3:
            if identity not in ids:
                continue
            manual = "commissioned_device"
        else:
            contact = channels.get(identity)
            if not contact or any(contact[k] != row[k] for k in ("label", "node_channels")):
                continue
            manual = contact["manual_control"]
        fields = {k: v for k, v in row.items() if k != "baseline"}
        rows.append({**fields, "manual_control": manual, "physical_target_confirmed": True, "use_device_range": True})
    if not rows:
        raise ValueError("No commissioned actuator has a reported property")
    return sorted(rows, key=lambda row: (row["node_id"], row["property"]))


def prepare(binding, score_file):
    current, room, configs, _ = current_room(binding)
    status, turn = configs["status"], configs["turn"]
    if room.get("grant_lifetime") != "until_revoked":
        raise ValueError("Select the repeatable employee room")
    if "property_control" in room:
        if "property_registration" not in turn:
            raise ValueError("A different property enrollment is active")
        return current
    if not score_file or Path(score_file).name != score_file or not score_file.endswith(".key"):
        raise ValueError("Use the original property scoring key filename")
    key = current.parent / score_file
    require_private_paths([key])
    contacts = channel_policy(turn)["contacts"] if "channel_registration" in turn else []
    lamps = [turn["target"], *turn.get("additional_lamps", {}).values()]
    catalog, _ = live_catalog(status, "properties", registered_gateway_reader(status))
    parent = turn["approval_digest"]
    config = {**turn, "property_registration": parent, "property_web_score_key_file": str(key)}
    policy = {k: turn[k] for k in ("actor", "thread")}
    policy.update(gateway_identity=status["gateway_identity"], parent_approval_sha256=parent, expires_at=None,
                  properties=commissioned_properties(catalog, lamps, contacts))
    for field, filename in (("web_key", turn["web_key_file"]), ("web_score_key", key)):
        policy[field + "_sha256"] = hashlib.sha256(Path(filename).read_bytes().strip()).hexdigest()
    validate_property_policy(config, policy)
    path = property_policy_path(config)
    require_private_paths([path.parent])
    save_once(path, policy, readable_policy=True)
    section = {"web_key_file": room["control"]["web_key_file"], "web_score_key_file": score_file,
               "approval_parent_sha256": parent}
    raw = json.dumps({**room, "property_control": section}, sort_keys=True).encode()
    candidate = current.parent / ("room-properties-" + hashlib.sha256(raw).hexdigest() + ".json")
    site.write_immutable(candidate, raw)
    site.validated_configs(candidate)
    return candidate


if __name__ == "__main__":
    print(json.dumps(enrollment_cli(prepare, __doc__)))
