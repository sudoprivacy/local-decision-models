"""Provision the credential files of an already bound Windows office site."""

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path


def require_private_paths(paths):
    # Evaluate Windows ACLs by SID, including inherited grants, before writing any secrets.
    check = r"""
$ErrorActionPreference='Stop'
$sid=[System.Security.Principal.SecurityIdentifier]
$allowed=@('S-1-5-18','S-1-5-32-544',[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value)
foreach ($path in (ConvertFrom-Json $env:LDM_CREDENTIAL_PATHS)) {
    $acl=if ([IO.Directory]::Exists($path)) {[IO.Directory]::GetAccessControl($path)} else {[IO.File]::GetAccessControl($path)}
    if ($allowed -notcontains $acl.GetOwner($sid).Value) {exit 2}
    $rules=@($acl.GetAccessRules($true,$true,$sid) | Where-Object AccessControlType -eq Allow)
    if ($rules.Count -eq 0) {exit 2}
    foreach ($rule in $rules) {if ($allowed -notcontains $rule.IdentityReference.Value) {exit 2}}
}
"""
    for path in paths:
        info = path.lstat()
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Unexpected reparse point in credential storage")
        if not path.is_dir() and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise ValueError("Expected a regular, unlinked credential or profile file")
    env = dict(os.environ, LDM_CREDENTIAL_PATHS=json.dumps([str(path) for path in paths]))
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    check_acl = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", check],
        env=env,
        capture_output=True,
        timeout=20,
    )
    if check_acl.returncode:
        raise ValueError("Could not verify owner-only, administrator and SYSTEM access")


def service_credential_names(doc):
    control = doc["control"]
    names = {"web_key": control["web_key_file"], "model_key": control["model_key_file"]}
    if "web_score_key_file" in control:
        names["web_score_key"] = control["web_score_key_file"]
    curtain = doc.get("curtain_control")
    if curtain is not None:
        if any(curtain[k] != control[k] for k in ("web_key_file", "model_key_file", "owner_token_file")):
            raise ValueError("Curtain and lamp must share the site's transport, model and owner files")
        if "web_score_key_file" in curtain:
            names["curtain_web_score_key"] = curtain["web_score_key_file"]
    channel = doc.get("channel_control")
    if channel is not None:
        if channel["web_key_file"] != control["web_key_file"]:
            raise ValueError("Contacts and lamp must share the site's transport file")
        names["channel_web_score_key"] = channel["web_score_key_file"]
    prop = doc.get("property_control")
    if prop is not None:
        if prop["web_key_file"] != control["web_key_file"]:
            raise ValueError("Device properties and lamp must share the site transport file")
        names["property_web_score_key"] = prop["web_score_key_file"]
    return names


def credential_paths(doc, status, folder):
    filenames = [doc["status_key_file"], *service_credential_names(doc).values(), doc["control"]["owner_token_file"]]
    if not all(
        re.fullmatch(r"[A-Za-z0-9_-]+\.key", name) and not os.path.isreserved(name) for name in filenames
    ):
        raise ValueError("Expected simple credential filenames")
    if len(set(name.lower() for name in filenames)) != len(filenames):
        raise ValueError("Each credential needs its own file")
    paths = [folder / name for name in filenames]
    if paths[0] != Path(status["status_key_file"]):
        raise ValueError("Status credential differs from the registered site")
    return paths


def provision(data, profile, delivery):
    if profile.parent != data / "read-profile" or profile != profile.resolve(strict=True):
        raise ValueError("Use a profile from the installed site's private read-profile directory")
    folder = profile.parent
    require_private_paths([data, folder, profile, data / "status.json"])
    raw = profile.read_bytes()
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), delivery["profile_sha256"]):
        raise ValueError("Delivered credentials do not match this profile revision")
    doc = json.loads(raw)
    status = json.loads((data / "status.json").read_bytes())
    target = doc["target"]
    if (
        doc["schema_version"] != 1
        or any(type(d.get("expires_at")) not in (int, float) or not time.time() < d["expires_at"] < float("inf")
               for d in (doc, status))
        or any(doc[k] != status[k] for k in ("actor", "thread"))
        or set(target) != {"gateway_identity", "room_id", "node_id", "product_type"}
        or any(type(v) is not type(status[k]) or v != status[k] for k, v in target.items())
        or target["product_type"] != 3
    ):
        raise ValueError("Profile does not match the current valid single-lamp enrollment")

    paths = credential_paths(doc, status, folder)
    status_file, *service_files, owner = paths
    require_private_paths([path for path in paths if os.path.lexists(path)])
    fields = service_credential_names(doc)
    if set(delivery) != {"profile_sha256", *fields}:
        raise ValueError("Credential delivery differs from this profile")
    supplied = [delivery[k] for k in fields]
    if not all(isinstance(v, str) and re.fullmatch(r"[!-~]{32,512}", v) for v in supplied):
        raise ValueError("Invalid service credential")
    wanted = {path: value.encode() for path, value in zip(service_files, supplied, strict=True)}
    wanted[owner] = owner.read_bytes().strip() if owner.exists() else secrets.token_urlsafe(48).encode()
    all_keys = [status_file.read_bytes().strip(), *wanted.values()]
    if min(map(len, all_keys)) < 32 or len(set(all_keys)) != len(all_keys):
        raise ValueError("Credentials must be distinct and have at least 32 bytes")
    missing = {}
    for path, value in wanted.items():
        if path.exists():
            if not hmac.compare_digest(path.read_bytes().strip(), value):
                raise ValueError("Existing credential differs; nothing replaced")
        else:
            missing[path] = value

    with ExitStack() as cleanup:
        staged = {}
        for path in missing:
            fd, name = tempfile.mkstemp(dir=folder, prefix=".credential-")
            os.close(fd)
            temporary = Path(name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            staged[path] = temporary
        if staged:
            require_private_paths(list(staged.values()))
        for path, temporary in staged.items():
            temporary.write_bytes(missing[path])
        for path, temporary in staged.items():
            os.rename(temporary, path)  # Windows refuses to replace a file created concurrently.
    if not all(hmac.compare_digest(path.read_bytes().strip(), value) for path, value in wanted.items()):
        raise ValueError("Credential readback failed")
    return {"credential_files_verified": len(wanted), "created": len(missing), "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    opt = parser.parse_args()
    if os.name != "nt":
        raise ValueError("Run on the enrolled Windows site")
    # Reuse the installed MSI lock so registration and provisioning cannot race.
    sys.path.insert(0, str(Path(os.environ["LOCALAPPDATA"]) / "MossWork Office Gateway/scripts"))
    from office_site import DATA, installation_lock

    payload = sys.stdin.buffer.read(4097)
    if len(payload) > 4096:
        raise ValueError("Invalid delivery size")
    delivery = json.loads(payload)
    with installation_lock():
        return provision(DATA, opt.profile.absolute(), delivery)


if __name__ == "__main__":
    try:
        result = main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as error:
        print(json.dumps({"provisioned": False, "reason": str(error)[:160]}))
        sys.exit(1)
    print(json.dumps(result))
