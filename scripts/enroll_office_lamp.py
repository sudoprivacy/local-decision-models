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

from compare_lamp_observations import IncompleteObservation, compare, observation
from provision_office_lamp_credentials import credential_paths, require_private_paths
from site_lamp_status import registered_reader

from ldm.contracts import DomainError
from ldm.home_profile import build_home_profile


class AwaitingSwitch(ValueError):
    """The full lamp inventory still matches the preceding accepted state."""


def grant_runtime_read(path):
    """The elevated signer and the per-user MSI run with the same user SID."""
    directories = [path.parent]
    target_root = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels" / "single-lamp" / "targets"
    if path.parent.parent == target_root and re.fullmatch(r"[a-f0-9]{64}", path.parent.name):
        directories = [target_root.parent, target_root, path.parent]
    require_private_paths([*directories, path])
    check = r"""
$ErrorActionPreference = 'Stop'
$path = $env:LDM_SIGNED_LAMP_FILE
$sidType = [Security.Principal.SecurityIdentifier]
$user = [Security.Principal.WindowsIdentity]::GetCurrent().User
$owners = @('S-1-5-18', 'S-1-5-32-544')
$write = [Security.AccessControl.FileSystemRights]'Write,Delete,DeleteSubdirectoriesAndFiles,ChangePermissions,TakeOwnership'
[string[]]$directories = ConvertFrom-Json $env:LDM_SIGNED_LAMP_DIRECTORIES
$parents = @($directories | ForEach-Object { [IO.Directory]::GetAccessControl($_) })
$file = [IO.File]::GetAccessControl($path)
foreach ($acl in ($parents + @($file))) {
    if ($owners -notcontains $acl.GetOwner($sidType).Value) { throw 'Expected an administrator-owned policy location' }
    foreach ($rule in $acl.GetAccessRules($true, $true, $sidType)) {
        if ($rule.IdentityReference -eq $user -and $rule.AccessControlType -eq 'Allow' -and ($rule.FileSystemRights -band $write)) {
            throw 'The service account can modify the policy or its directory'
        }
    }
}
$readRule = [Security.AccessControl.FileSystemAccessRule]::new($user, 'Read', 'Allow')
$file.AddAccessRule($readRule)
[IO.File]::SetAccessControl($path, $file)
# The non-elevated installer verifies this directory's attributes and ACL by exact path.
$metadata = [Security.AccessControl.FileSystemAccessRule]::new($user, 'Traverse,ReadAttributes,ReadPermissions', 'Allow')
for ($i = 0; $i -lt $directories.Count; $i++) {
    $parents[$i].AddAccessRule($metadata)
    [IO.Directory]::SetAccessControl($directories[$i], $parents[$i])
}
"""
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", check],
        env=dict(os.environ, LDM_SIGNED_LAMP_FILE=str(path),
                 LDM_SIGNED_LAMP_DIRECTORIES=json.dumps([str(p) for p in directories])),
        capture_output=True, timeout=20,
    )
    if result.returncode:
        raise PermissionError("Could not publish a service-readable policy in the administrator-owned directory")


def save_once(path, value, *, pretty=False, readable_policy=False):
    """Publish a complete file; Windows rename refuses to replace an existing destination."""
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            text = json.dumps(value, ensure_ascii=not pretty, indent=2 if pretty else None)
            temporary.write_text(text, encoding="utf-8")
            if readable_policy:
                grant_runtime_read(temporary)
            try:
                os.rename(temporary, path)
                return
            except FileExistsError:
                pass  # A concurrent publisher won; verify its contents below.
        finally:
            temporary.unlink(missing_ok=True)
    if json.loads(path.read_bytes()) != value:
        raise ValueError("An existing record differs; it has been preserved")
    if readable_policy:
        grant_runtime_read(path)


def extra_lamp_targets(status, control):
    labels = control.get("additional_lamps", [])
    if not isinstance(labels, list) or not all(isinstance(label, str) and label for label in labels):
        raise ValueError("Expected a list of registered lamp labels")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate additional lamp label")
    targets = {}
    handles = set()
    for label in labels:
        rows = [r for r in status.get("read_nodes", []) if r["label"] == label]
        if len(rows) != 1 or rows[0]["product_type"] != 3 or rows[0]["node_id"] == status["node_id"]:
            raise ValueError("Additional lamp must match a distinct enrolled read target")
        row = rows[0]
        target = {k: row[k] for k in ("room_id", "node_id", "product_type")}
        target["gateway_identity"] = status["gateway_identity"]
        physical = json.dumps([target["gateway_identity"], target["node_id"]], separators=(",", ":"))
        handle = hashlib.sha256(physical.encode("ascii")).hexdigest()
        if handle in handles:
            raise ValueError("Several labels identify the same lamp")
        handles.add(handle)
        targets[label] = (handle, target)
    return targets


def enrollment(data, profile, label=None):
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
    if label is not None:
        targets = extra_lamp_targets(status, doc["control"])
        if label not in targets:
            raise ValueError("This profile does not request the selected lamp")
        handle, target = targets[label]
        status = {**status, **target, "target_handle": handle}
    return status, hashlib.sha256(raw).hexdigest(), hashlib.sha256(keys[-1]).hexdigest()


def sample(status, case):
    reader = registered_reader(status)
    nodes = reader.query("gateway_get.node")
    return build_home_profile({"nodes": nodes}, case, datetime.now(UTC).isoformat())


def commission(root, data, profile, phase, case, witness, label=None):
    status, revision, owner = enrollment(data, profile, label)
    state = root / "state"
    require_private_paths([root, state])
    if label is not None:
        policy_root = root / "targets" / status["target_handle"]
        for folder in (policy_root.parent, policy_root):
            if phase == "begin":
                folder.mkdir(exist_ok=True)
            require_private_paths([folder])
        root = policy_root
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
            _, sampled_at, states = observation(snapshot)
            if ref not in states:
                raise ValueError("The registered lamp is missing from the snapshot")
            if phase == "toggled":
                _, baseline_at, original = observation(json.loads(samples[0].read_bytes()))
                if sampled_at <= baseline_at:
                    raise IncompleteObservation("reused_or_unordered_snapshots")
                if states == original:
                    raise AwaitingSwitch("Still waiting for the registered lamp's isolated power change")
                expected = original.copy()
                power, bright, kelvin = original[ref]
                expected[ref] = (not power, bright, kelvin)
                if states != expected:
                    raise ValueError("Lamp inventory or properties changed outside the requested power switch")
            elif phase == "restored":
                previous = [json.loads(p.read_bytes()) for p in samples[:index]]
                try:
                    matched, _ = compare([*previous, snapshot])
                except IncompleteObservation as error:
                    if str(error) == "initial_state_not_restored" and states == observation(previous[1])[2]:
                        raise AwaitingSwitch("Waiting for the registered lamp to return to its initial state") from error
                    raise
                if matched != ref:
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
    save_once(destination, policy, readable_policy=True)
    return {"case": case, "policy_verified": True, "device_commands_sent": 0}


def observe_cycle(capture, case, wait_seconds, report):
    """Report each durable sample before the independent operator takes the next step."""
    if wait_seconds < 1:
        raise ValueError("Expected a positive number of seconds per transition")
    if case is None:
        baseline = capture("begin", None)
        case = baseline["case"]
        report(baseline)
    for phase in ("toggled", "restored"):
        deadline = time.monotonic() + wait_seconds
        announced = False
        while True:
            try:
                receipt = capture(phase, case)
            except AwaitingSwitch:
                if not announced:
                    report({"case": case, "waiting_for": phase, "device_commands_sent": 0})
                    announced = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for {phase}; resume with --case {case}")
                time.sleep(min(1, remaining))
                continue
            report(receipt)
            break
    return {"case": case, "observations_complete": True, "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("begin", "toggled", "restored", "observe", "confirm"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--wait-seconds", type=int, help="Time to wait for each independent switch in observe mode (default 180)")
    parser.add_argument("--lamp-label", help="Additional lamp label from this site's registered read inventory")
    parser.add_argument(
        "--witnessed-control",
        choices=("app", "wall"),
        help="Attest that an independent operator identified, switched and restored the lamp",
    )
    args = parser.parse_args()
    if args.wait_seconds is not None and args.phase != "observe":
        parser.error("--wait-seconds applies to observe")
    if args.phase == "observe" and args.witnessed_control is not None:
        parser.error("Use confirm to attest to the independent control after observation")
    if os.name != "nt" or not ctypes.windll.shell32.IsUserAnAdmin():
        raise PermissionError("An elevated office deployment administrator is required")
    from office_site import DATA, installation_lock

    root = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels/single-lamp"

    def capture(phase, case):
        with installation_lock():
            return commission(root, DATA, args.profile.absolute(), phase, case, args.witnessed_control, args.lamp_label)

    if args.phase == "observe":
        return observe_cycle(capture, args.case, 180 if args.wait_seconds is None else args.wait_seconds,
                             lambda receipt: print(json.dumps(receipt), flush=True))
    return capture(args.phase, args.case)


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except (OSError, KeyError, ValueError, TypeError, DomainError, subprocess.SubprocessError) as error:
        print(json.dumps({"enrollment": "incomplete", "reason": str(error)[:180], "device_commands_sent": 0}))
        sys.exit(1)
