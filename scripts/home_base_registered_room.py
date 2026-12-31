"""Read one enrolled MossWork room into a private, state-free planning catalog.

Run with the installed office interpreter. This helper uses only the existing
status endpoint. On failure the command prints no raw exception or credentials.
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import stat
import subprocess
import sys
import time
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import NamedTuple


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_field")
    return result


def _read(root, name):
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("invalid_scan_path")
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def verified_scan(root, *, gateway_identity=None, protect=None):
    """Shared by the offline scan importer and the standalone installed-runtime reader."""
    from ldm.home_profile import build_home_profile
    from ldm.home_setup import room_setup

    if protect is not None:
        protect([root, root / "home-connection-receipt.json", root / "gateways.private.json"])
    receipt = _read(root, "home-connection-receipt.json")
    if (
        receipt["mode"] != "local_gateway_onboarding"
        or receipt["discovery_complete"] is not True
        or receipt["status"] != "read_only_connected"
        or receipt["control_permission_granted"] is not False
        or receipt["gateways_discovered"] != 1
        or receipt["gateways_connected"] != 1
    ):
        raise ValueError("single_gateway_scan_required")
    (gateway,) = receipt["gateways"]
    connection = gateway["connection_id"]
    if gateway["status"] != "read_only_connected" or not re.fullmatch("[a-f0-9]{32}", connection):
        raise ValueError("invalid_gateway_receipt")
    registry = _read(root, "gateways.private.json")
    ((identity, active),) = (
        (key, row) for key, row in registry["gateways"].items() if row["observed_this_run"] is True
    )
    if (
        registry["version"] != 1
        or (gateway_identity is not None and identity != gateway_identity)
        or identity != active["mac"] + "/" + active["did"]
        or active["connection_id"] != connection
        or active["status"] != "read_only_connected"
    ):
        raise ValueError("different_gateway")
    folder = Path("gateways") / connection
    if protect is not None:
        protect(
            [
                root / "gateways",
                root / folder,
                root / folder / "profile.private.json",
                root / folder / "inventory.private.json",
            ]
        )
    saved = _read(root, folder / "profile.private.json")
    raw = _read(root, folder / "inventory.private.json")
    if raw["status"] != "read_only_connected":
        raise ValueError("invalid_scan_result")
    inventory, topology = raw["inventory"], raw["topology"]
    counts = {name: len(rows) for name, rows in inventory.items()}
    if (
        raw["inventory_counts"] != counts
        or gateway["inventory_counts"] != counts
        or raw["topology_count"] != len(topology)
        or gateway["topology_count"] != len(topology)
    ):
        raise ValueError("different_scan_counts")
    profile = build_home_profile(inventory, connection, active["last_seen_at"])
    aliases = active["room_alias_numbers"].copy()
    profile["mosswork_setup"] = room_setup(profile, topology, aliases)
    if (
        profile != saved
        or aliases != active["room_alias_numbers"]
        or profile["mosswork_setup"]["needs_review"]
        or any(row["room_id"] <= 0 for row in profile["mosswork_setup"]["rooms"])
    ):
        raise ValueError("discovery_profile_mismatch")
    # An unmatched topology node could be a missing member of an all-lamps plan.
    nodes = [r["id"] for r in topology if r.get("nt") == 2]
    if any(type(x) is not int for x in nodes) or sorted(nodes) != sorted(r["id"] for r in inventory["nodes"]):
        raise ValueError("partial_inventory")
    return profile, topology


def _key(name):
    if (
        type(name) is not str
        or not name
        or len(name) > 40
        or name != name.strip()
        or not name.isprintable()
        or "<|" in name
    ):
        raise ValueError("invalid_name")
    s = unicodedata.normalize("NFKC", name).casefold()
    key = "".join(c for c in s if not (c.isspace() or unicodedata.category(c).startswith("P")))
    if not key:
        raise ValueError("empty_name")
    return key


def _members(status):
    room = status["room_id"]
    rows = status["read_nodes"]
    if type(room) is not int or room <= 0 or type(rows) is not list or not 1 <= len(rows) <= 64:
        raise ValueError("missing_room")
    labels = {}
    ids = set()
    for row in rows:
        n, pt, label = row["node_id"], row["product_type"], row["label"]
        _key(label)
        if (
            type(n) is not int
            or n <= 0
            or n in ids
            or label in labels
            or type(pt) is not int
            or pt not in (3, 6, 7, 13, 138)
            or type(row["room_id"]) is not int
            or row["room_id"] != room
        ):
            raise ValueError("invalid_read_scope")
        ids.add(n)
        labels[label] = pt
    return labels


def catalog(room, members, observation, nonce, started, finished):
    """The registered subset is not necessarily the entire physical room."""
    _key(room)
    observed = datetime.fromisoformat(observation["observed_at"])
    if (
        not nonce
        or observation["request_id"] != nonce
        or observed.utcoffset() is None
        or not started - 0.001 <= observed.timestamp() <= finished
        or not 0 <= finished - observed.timestamp() <= 5
    ):
        raise ValueError("unverified_observation")
    devices = observation["devices"]
    if type(devices) is not list or not devices or len(devices) != len(members):
        raise ValueError("incomplete_observation")
    names = {}
    output = {}
    for row in devices:
        label, pt, state = row["label"], row["product_type"], row["state"]
        if (
            type(pt) is not int
            or members.get(label) != pt
            or label in output
            or row["online"] is not True
            or type(state) is not dict
        ):
            raise ValueError("unavailable_device")
        item = dict(label=label, product_type=pt, state={})
        for field in ("label", "display_name"):
            if field in row:
                key = _key(row[field])
                if names.setdefault(key, label) != label:
                    raise ValueError("ambiguous_alias")
                item[field] = row[field]
        if pt in (7, 13):
            values = state.get("channel_power")
            allowed = {"1", "2"} if pt == 7 else set("123456")
            if (
                type(values) is not dict
                or not values
                or not values.keys() <= allowed
                or not all(type(v) is bool for v in values.values())
            ):
                raise ValueError("unknown_channels")
            item["state"]["channel_power"] = dict.fromkeys(sorted(values))
        output[label] = item
    return dict(room=room, registered_rooms=[room], snapshot={"devices": [output[k] for k in sorted(output)]})


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)


def registration(binding):
    import office_site as site
    from provision_office_lamp_credentials import require_private_paths

    pins = {}

    def load(path):
        raw = path.read_bytes()
        pins[path] = hashlib.sha256(raw).digest()
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)

    data = site.DATA
    folder = data / "read-profile"
    pointer = data / "enrolled.json"
    active = data / "status.json"
    require_private_paths([data, folder, pointer, active, binding.parent, binding])
    profile_path = Path(load(pointer)["profile"])
    if profile_path.parent != folder or profile_path.resolve(strict=True) != profile_path:
        raise ValueError("unexpected_profile")
    require_private_paths([profile_path])
    profile, status, employee = map(load, (profile_path, active, binding))
    leaf = profile["status_key_file"]
    if not leaf or Path(leaf).name != leaf or folder / leaf != Path(status["status_key_file"]):
        raise ValueError("unexpected_registration")
    key = folder / leaf
    require_private_paths([key])
    if "grant_lifetime" in status:
        approval = site.durable_binding(profile_path, profile)
        if any(status.get(k) != v for k, v in approval.items()):
            raise ValueError("changed_approval")
        digest = approval["approval_digest"]
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("changed_approval")
        proof = folder / f"lamp-{digest}.approved"
        if Path(approval["approval_file"]) != proof:
            raise ValueError("changed_approval")
        pins[proof] = hashlib.sha256(digest.encode("ascii")).digest()
        if pins[profile_path].hex() != digest:
            parent = folder / f"single-lamp-{digest}.json"
            if parent == profile_path:
                raise ValueError("changed_approval")
            pins[parent] = bytes.fromhex(digest)
        require_private_paths([proof])
    key_bytes = key.read_bytes()
    pins[key] = hashlib.sha256(key_bytes).digest()
    pid, created = _active(profile, status, employee, key_bytes, active, key)
    _check_files(pins)
    return pid, created, tuple(pins.items()), status, employee


def _active(profile, status, employee, key_bytes, active, key):
    import check_office_room_read as check
    import office_site as site

    checks = check.check_registration(profile, status, employee, key_bytes.strip())
    proc = site.owned("status")
    port = status["port"]
    if (
        not checks
        or not all(checks.values())
        or type(port) is not int
        or not 1 <= port <= 65535
        or not proc
        or not site.listening(proc, port)
        or max(active.stat().st_mtime, key.stat().st_mtime) > proc.create_time()
    ):
        raise ValueError("inactive_registration")
    return proc.pid, proc.create_time()


def _check_files(pins):
    for path, expected in pins.items():
        if hashlib.sha256(path.read_bytes()).digest() != expected:
            raise ValueError("registration_changed")


def recheck(binding, initial):
    """Only for an in-process result of registration(). Never accept pins from a client.

    Check all the same files in a single ACL pass. The original approval chain
    remains valid only while the exact profile, parent and proof are unchanged.
    Re-evaluate time-sensitive checks and the listener on every use.
    """
    import office_site as site
    from provision_office_lamp_credentials import require_private_paths

    pid, created, fingerprint, status, employee = initial
    data = site.DATA
    folder = data / "read-profile"
    pointer, active = data / "enrolled.json", data / "status.json"
    pins = dict(fingerprint)
    key = Path(status["status_key_file"])
    if not {pointer, active, binding, key} <= pins.keys() or key.parent != folder:
        raise ValueError("registration_changed")
    require_private_paths(list(dict.fromkeys([data, folder, binding.parent, *pins])))
    _check_files(pins)
    profile = Path(_load(pointer)["profile"])
    if profile not in pins or profile.parent != folder or profile.resolve(strict=True) != profile:
        raise ValueError("registration_changed")
    if _active(_load(profile), status, employee, key.read_bytes(), active, key) != (pid, created):
        raise ValueError("registration_changed")
    _check_files(pins)


_SCAN_ACL = r"""
$ErrorActionPreference = 'Stop'
$sid = [System.Security.Principal.SecurityIdentifier]
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$rows = foreach ($item in (ConvertFrom-Json $env:LDM_SCAN_PATHS)) {
    $acl = if ([IO.Directory]::Exists($item)) {
        [IO.Directory]::GetAccessControl($item)
    } else {
        [IO.File]::GetAccessControl($item)
    }
    $rules = $acl.GetAccessRules($true, $true, $sid)
    $allow = @($rules | Where-Object AccessControlType -eq Allow | ForEach-Object {$_.IdentityReference.Value})
    [pscustomobject]@{owner=$acl.GetOwner($sid).Value;allow=$allow}
}
ConvertTo-Json -InputObject @{user=$user;rows=@($rows)} -Depth 4 -Compress
"""


def _verify_scan_acl(report, count):
    """Resolve OWNER RIGHTS against each verified owner, never against the parent directory."""
    user, rows = report["user"], report["rows"]
    if not isinstance(user, str) or not user or type(rows) is not list or not rows or len(rows) != count:
        raise ValueError("incomplete_scan_acl")
    trusted = {user, "S-1-5-18", "S-1-5-32-544"}
    for row in rows:
        owner, grants = row["owner"], row["allow"]
        if owner not in trusted or type(grants) is not list or not grants:
            raise ValueError("unverified_scan_owner")
        for identity in grants:
            if (owner if identity == "S-1-3-4" else identity) not in trusted:
                raise ValueError("unexpected_scan_grant")


def _protect_scan(paths):
    """Only for autoscan files. Registration and keys use the installer's own verifier."""
    for path in paths:
        info = path.lstat()
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or not (
            stat.S_ISDIR(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        ):
            raise ValueError("invalid_scan_path")
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", _SCAN_ACL],
        env=dict(os.environ, LDM_SCAN_PATHS=json.dumps([str(p) for p in paths])),
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        timeout=20,
        check=True,
    )
    _verify_scan_acl(json.loads(result.stdout, object_pairs_hook=_unique), len(paths))


class _Scope(NamedTuple):
    room: str
    names: list[str]
    channels: dict[str, set[str]]
    room_bindings: tuple[tuple[str, str], ...]


def _live_scope(root, status, alias, protect):
    """Bind the current scan to the enrollment. Other rooms supply names only."""
    identity = status["gateway_identity"]
    if type(identity) is not str or not identity:
        raise ValueError("missing_gateway_identity")
    protect([root, root / "readiness.json"])
    ready = _read(root, "readiness.json")
    profile, _ = verified_scan(root, gateway_identity=identity, protect=protect)
    setup = profile["mosswork_setup"]["rooms"]
    checked, observed, expires = (
        datetime.fromisoformat(s) for s in (ready["checked_at"], profile["observed_at"], ready["valid_until"])
    )
    # A successful home_autoscan cycle is valid for 60 s plus 45 s grace.
    if (
        ready != _read(root, "readiness.json")
        or ready["status"] != "ready"
        or ready["gateways"] != 1
        or ready["unresolved"] != 0
        or ready["rooms"] != len(setup)
        or ready["read_targets"] != sum(len(r["read_nodes"]) for r in setup)
        or any(t.utcoffset() is None for t in (checked, observed, expires))
        or not checked.timestamp() <= observed.timestamp() <= time.time() < expires.timestamp()
        or (expires - checked).total_seconds() > 105
    ):
        raise ValueError("unverified_live_scan")

    room_id = status["room_id"]
    (group,) = (row for row in setup if row["room_id"] == room_id and row["within_site_limit"])
    products = {row["node_id"]: row["product_type"] for row in group["read_nodes"]}
    nodes = {int(row["ref"].rsplit("/", 1)[1]): row for row in profile["collections"]["nodes"]}
    channels = {}
    for row in status["read_nodes"]:
        node, kind = row["node_id"], row["product_type"]
        if products.get(node) != kind:
            raise ValueError("different_discovered_member")
        if kind in (7, 13):
            channels[row["label"]] = set(nodes[node]["state"]["channel_power"])

    current = f"{profile['connection_id']}/1/{room_id}"
    rooms = profile["collections"]["rooms"]
    (actual,) = (row["name"] for row in rooms if row["ref"] == current)
    if len({_key(row["name"]) for row in rooms}) != len(rooms):
        raise ValueError("ambiguous_room_names")
    name = actual if alias is None else alias
    names = [name, *sorted(row["name"] for row in rooms if row["ref"] != current)]
    if len({_key(n) for n in names}) != len(names):
        raise ValueError("ambiguous_room_alias")
    return _Scope(name, names, channels, tuple(sorted((r["ref"], r["name"]) for r in rooms)))


def _attach_scope(doc, scope):
    by_name = {_key(n) for n in scope.names}
    if doc["room"] != scope.room:
        raise ValueError("room_changed")
    for device in doc["snapshot"]["devices"]:
        if any(_key(device[k]) in by_name for k in ("label", "display_name") if k in device):
            raise ValueError("room_device_collision")
        if device["product_type"] in (7, 13):
            if set(device["state"]["channel_power"]) != scope.channels[device["label"]]:
                raise ValueError("different_discovered_channels")
    return dict(doc, registered_rooms=scope.names)


def observe(room, binding, *, discovery=None, protect=None):
    initial = registration(binding)
    status, employee = initial[-2:]
    expected = _members(status)
    if discovery is not None:
        scope = _live_scope(discovery, status, room, protect)
        room = scope.room
    _key(room)
    nonce = uuid.uuid4().hex
    conn = http.client.HTTPConnection("127.0.0.1", status["port"], timeout=15)
    body = dict(actor=employee["actor"], thread=employee["thread"], request_id=nonce)
    start = time.time()
    try:
        conn.request(
            "POST",
            "/room-observation",
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + employee["status"]["service_key"],
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("read_failed")
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError("oversize_response")
    finally:
        conn.close()
    finished = time.time()
    result = catalog(room, expected, json.loads(raw, object_pairs_hook=_unique), nonce, start, finished)
    if discovery is not None:
        if scope != _live_scope(discovery, status, room, protect):
            raise ValueError("discovery_changed")
        result = _attach_scope(result, scope)
    if registration(binding) != initial:
        raise ValueError("registration_changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", help="Optional alias for the enrolled room. Defaults to its scanner name.")
    parser.add_argument("--binding", type=Path, required=True)
    args = parser.parse_args()
    try:
        base = Path(os.environ["LOCALAPPDATA"]) / "MossWork Office Gateway"
        if Path(sys.executable).resolve() != (base / "runtime/python.exe").resolve(strict=True):
            raise ValueError("require_field_runtime")
        sys.path[:0] = [str(base / "scripts"), str(base / "src")]
        import office_site as site

        doc = observe(
            args.room,
            args.binding.absolute(),
            discovery=site.DATA / "discovery",
            protect=_protect_scan,
        )
        payload = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except Exception as error:
        print("Catalog unavailable (" + type(error).__name__ + ")", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
