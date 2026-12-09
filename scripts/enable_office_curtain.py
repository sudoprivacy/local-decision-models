"""Enable the previously commissioned curtain for an existing repeatable employee room."""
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
from site_curtain_turn import curtain_policy_path, validate_curtain_policy
from site_lamp_status import registered_gateway_reader


def prepare(binding, score_file=None):
    current, room, configs, _ = current_room(binding)
    if room.get("grant_lifetime") != "until_revoked":
        raise ValueError("Select the approved repeatable employee room")
    if "curtain_control" in room:
        if "curtain_registration" not in configs["turn"]:
            raise ValueError("A different curtain deployment is active")
        return current
    status, turn = configs["status"], configs["turn"]
    source = curtain_policy_path(turn)
    require_private_paths([source.parent, source])
    previous = json.loads(source.read_bytes())
    catalog, _ = live_catalog(status, "curtain", registered_gateway_reader(status))
    target, = catalog
    if (any(previous.get(k) != v for k, v in target.items())
            or any(previous.get(k) != turn[k] for k in ("actor", "thread"))
            or previous.get("gateway_identity") != status["gateway_identity"]
            or previous.get("property") != "tp" or previous.get("physical_target_confirmed") is not True
            or previous.get("manual_control") not in ("app", "wall", "motor")):
        raise ValueError("The commissioned curtain differs from the live room")
    parent = turn["approval_digest"]
    if hashlib.sha256(current.read_bytes()).hexdigest() != parent:
        raise ValueError("The current room differs from its approved profile")
    section = {k: room["control"][k] for k in ("owner_token_file", "web_key_file", "model_key_file")}
    config = {**turn, "curtain_registration": parent}
    if "web_score_key_sha256" in previous or score_file:
        if not score_file or Path(score_file).name != score_file or not score_file.endswith(".key"):
            raise ValueError("Supply the original curtain scoring key filename")
        key = current.parent / score_file
        require_private_paths([key])
        if hashlib.sha256(key.read_bytes().strip()).hexdigest() != previous.get("web_score_key_sha256"):
            raise ValueError("Different curtain scoring credential")
        section["web_score_key_file"] = score_file
        config["curtain_web_score_key_file"] = str(key)
    section["approval_parent_sha256"] = parent
    policy = {**previous, "positions": list(range(101)), "parent_approval_sha256": parent, "expires_at": None}
    validate_curtain_policy(config, policy)
    save_once(curtain_policy_path(config), policy, readable_policy=True)
    raw = json.dumps({**room, "curtain_control": section}, sort_keys=True).encode()
    candidate = current.parent / ("room-curtain-" + hashlib.sha256(raw).hexdigest() + ".json")
    site.write_immutable(candidate, raw)
    site.validated_configs(candidate)
    return candidate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binding", type=Path, required=True)
    modes = ap.add_subparsers(dest="action", required=True)
    modes.add_parser("prepare").add_argument("--score-file")
    modes.add_parser("activate").add_argument("--profile", type=Path, required=True)
    args = ap.parse_args()
    admin = os.name == "nt" and bool(ctypes.windll.shell32.IsUserAnAdmin())
    if os.name != "nt" or admin != (args.action == "prepare"):
        raise PermissionError("Prepare as the site administrator and activate as the ordinary service user")
    with site.installation_lock():
        if args.action == "prepare":
            return {"profile": str(prepare(args.binding.absolute(), args.score_file)), "device_commands_sent": 0}
        return activate(args.binding.absolute(), args.profile.absolute())


if __name__ == "__main__":
    print(json.dumps(main()))
