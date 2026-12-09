"""Enable previously commissioned contact channels for the approved employee room."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

import office_site as site
from activate_office_actuators import activate
from activate_office_named_lamps import current_room
from enroll_office_actuators import live_catalog
from enroll_office_lamp import save_once
from provision_office_lamp_credentials import require_private_paths
from site_channel_turn import channel_policy_path, validate_channel_policy
from site_lamp_status import registered_gateway_reader


def commissioned_contacts(previous, catalog):
    """Match immutable identities and sibling channels, independent of enumeration order."""
    live = {(row["node_id"], row["channel"]): row for row in catalog}
    if len(live) != len(catalog):
        raise ValueError("Ambiguous contact inventory")
    for row in previous:
        current = live.get((row["node_id"], row["channel"]))
        if current is None or any(row.get(k) != value for k, value in current.items()):
            raise ValueError("A commissioned contact differs from the current inventory")


def prepare(binding, score_file):
    current, room, configs, _ = current_room(binding)
    status, turn = configs["status"], configs["turn"]
    if room.get("grant_lifetime") != "until_revoked":
        raise ValueError("Select the repeatable employee room")
    if "channel_control" in room:
        if "channel_registration" not in turn:
            raise ValueError("A different contact enrollment is active")
        return current
    source = channel_policy_path(turn)
    require_private_paths([source.parent, source])
    previous = json.loads(source.read_bytes())
    if previous.get("gateway_identity") != status["gateway_identity"] or any(
        previous.get(k) != turn[k] for k in ("actor", "thread")
    ):
        raise ValueError("Contact commissioning belongs to a different room")
    catalog, _ = live_catalog(status, "channels", registered_gateway_reader(status))
    commissioned_contacts(previous["contacts"], catalog)
    if not score_file or Path(score_file).name != score_file or not score_file.endswith(".key"):
        raise ValueError("Supply the original contact scoring key filename")
    key = current.parent / score_file
    require_private_paths([key])
    parent = turn["approval_digest"]
    config = {**turn, "channel_registration": parent, "channel_web_score_key_file": str(key)}
    policy = {**previous, "parent_approval_sha256": parent, "expires_at": None}
    validate_channel_policy(config, policy)
    save_once(channel_policy_path(config), policy, readable_policy=True)
    section = {"web_key_file": room["control"]["web_key_file"], "web_score_key_file": score_file,
               "approval_parent_sha256": parent}
    raw = json.dumps({**room, "channel_control": section}, sort_keys=True).encode()
    candidate = current.parent / ("room-contacts-" + hashlib.sha256(raw).hexdigest() + ".json")
    site.write_immutable(candidate, raw)
    site.validated_configs(candidate)
    return candidate


def enrollment_cli(prepare_family, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--binding", type=Path, required=True)
    phases = parser.add_subparsers(dest="action", required=True)
    phases.add_parser("prepare").add_argument("--score-file", required=True)
    phases.add_parser("activate").add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    if os.name != "nt" or bool(ctypes.windll.shell32.IsUserAnAdmin()) != (args.action == "prepare"):
        raise PermissionError("Prepare as the site administrator and activate as the employee service user")
    with site.installation_lock():
        if args.action == "prepare":
            return {"profile": str(prepare_family(args.binding.absolute(), args.score_file)), "device_commands_sent": 0}
        return activate(args.binding.absolute(), args.profile.absolute())


if __name__ == "__main__":
    print(json.dumps(enrollment_cli(prepare, __doc__)))
