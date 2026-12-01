"""Enroll one previously bound lamp from a witnessed switch-and-restore session on Windows."""

import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from compare_lamp_observations import compare, observation
from provision_office_lamp_credentials import credential_paths, require_private_paths
from site_lamp_status import registered_reader

from ldm.contracts import DomainError
from ldm.home_profile import build_home_profile


def save_once(path, value):
    """Publish a complete file; Windows rename refuses to replace an existing destination."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=True), encoding="utf-8")
        try:
            os.rename(temporary, path)
        except FileExistsError:
            if json.loads(path.read_bytes()) != value:
                raise ValueError("An existing record differs; it has been preserved") from None
    finally:
        temporary.unlink(missing_ok=True)


def enrollment(data, profile):
    if profile.parent != data / "read-profile" or profile.resolve(strict=True) != profile:
        raise ValueError("Select a staged profile in the registered site's read-profile folder")
    status_path = data / "status.json"
    require_private_paths([data, profile.parent, profile, status_path])
    raw = profile.read_bytes()
    doc = json.loads(raw)
    status = json.loads(status_path.read_bytes())
    target = doc["target"]
    if (
        doc["schema_version"] != 1
        or doc["control"].get("grant_mode") != "repeatable"
        or not doc["control"].get("grant")
        or not all(
            isinstance(d["expires_at"], (int, float)) and time.time() < d["expires_at"] < float("inf")
            for d in (doc, status)
        )
        or any(doc[k] != status[k] for k in ("actor", "thread"))
        or set(target) != {"gateway_identity", "room_id", "node_id", "product_type"}
        or any(type(v) is not type(status[k]) or v != status[k] for k, v in target.items())
        or target["product_type"] != 3
        or profile.parent / doc["status_key_file"] != Path(status["status_key_file"])
    ):
        raise ValueError("A valid repeatable profile matching the active read enrollment is required")
    paths = credential_paths(doc, status, profile.parent)
    require_private_paths(paths)
    keys = [p.read_bytes().strip() for p in paths]
    if min(map(len, keys)) < 32 or len(set(keys)) != len(keys):
        raise ValueError("Enrolled credentials must be complete and distinct")
    archive = profile.parent / doc["control"]["lamp_module_zip"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != doc["control"]["lamp_module_sha256"]:
        raise ValueError("Field module differs from the reviewed release")
    return status, hashlib.sha256(raw).hexdigest(), hashlib.sha256(keys[-1]).hexdigest()


def sample(status, case):
    reader = registered_reader(status)
    nodes = reader.query("gateway_get.node")
    return build_home_profile({"nodes": nodes}, case, datetime.now(UTC).isoformat())


def commission(root, data, profile, phase, case, witness):
    status, revision, owner = enrollment(data, profile)
    state = root / "state"
    require_private_paths([root, state])
    target = {k: status[k] for k in ("gateway_identity", "room_id", "node_id")}
    binding = {"profile_sha256": revision, "owner_token_sha256": owner, **target}
    if phase == "begin":
        case = uuid.uuid4().hex
        folder = root / ("commission-" + case)
        folder.mkdir()
        require_private_paths([folder])
        save_once(folder / "binding.json", binding)
    else:
        if not isinstance(case, str) or not re.fullmatch(r"[0-9a-f]{32}", case):
            raise ValueError("Supply the case returned by begin")
        folder = root / ("commission-" + case)
        require_private_paths([folder, folder / "binding.json"])
        if json.loads((folder / "binding.json").read_bytes()) != binding:
            raise ValueError("Enrollment changed since the beginning of this case")
    phases = ("begin", "toggled", "restored")
    index = phases.index(phase) if phase in phases else len(phases)
    samples = [folder / (name + ".json") for name in phases]
    if index:
        require_private_paths(samples[:index])
    if phase in phases:
        path = samples[index]
        if not path.exists():
            snapshot = sample(status, case)
            ref = f"{case}/2/{target['node_id']}"
            states = observation(snapshot)[2]
            if ref not in states:
                raise ValueError("The registered lamp is missing from the snapshot")
            if phase == "toggled":
                original = observation(json.loads(samples[0].read_bytes()))[2]
                expected = original.copy()
                power, bright, kelvin = original[ref]
                expected[ref] = (not power, bright, kelvin)
                if states != expected:
                    raise ValueError("Still waiting for the registered lamp's isolated power change")
            elif phase == "restored":
                if compare([*(json.loads(p.read_bytes()) for p in samples[:index]), snapshot])[0] != ref:
                    raise ValueError("The restored observation does not match this case")
            save_once(path, snapshot)
        require_private_paths([path])
        return {"case": case, "captured": phase, "device_commands_sent": 0}
    if phase != "confirm" or witness not in ("app", "wall"):
        raise ValueError("After independent confirmation, specify the app or wall control used")
    raw_samples = [p.read_bytes() for p in samples]
    ref, _ = compare([json.loads(s) for s in raw_samples])
    if ref != f"{case}/2/{target['node_id']}":
        raise ValueError("The independently switched lamp differs from the enrolled target")
    witness_record = {
        "control": witness,
        "sample_sha256": [hashlib.sha256(s).hexdigest() for s in raw_samples],
    }
    policy = {
        **target,
        "physical_target_confirmed": True,
        "manual_recovery_verified": True,
        "owner_token_sha256": owner,
    }
    destination = root / "policy.private.json"
    if os.path.lexists(destination):
        require_private_paths([destination])
    save_once(folder / "witness.json", witness_record)
    save_once(destination, policy)
    return {"case": case, "policy_verified": True, "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("begin", "toggled", "restored", "confirm"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument(
        "--witnessed-control",
        choices=("app", "wall"),
        help="Attest that an independent operator identified, switched and restored the lamp",
    )
    args = parser.parse_args()
    if os.name != "nt" or not ctypes.windll.shell32.IsUserAnAdmin():
        raise PermissionError("An elevated office deployment administrator is required")
    from office_site import DATA, installation_lock

    root = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels/single-lamp"
    with installation_lock():
        return commission(root, DATA, args.profile.absolute(), args.phase, args.case, args.witnessed_control)


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except (OSError, KeyError, ValueError, TypeError, DomainError, subprocess.SubprocessError) as error:
        print(json.dumps({"enrollment": "incomplete", "reason": str(error)[:180], "device_commands_sent": 0}))
        sys.exit(1)
