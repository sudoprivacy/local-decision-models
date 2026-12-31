"""Read one enrolled MossWork room into a private, state-free planning catalog.

Run with the installed office interpreter. This helper uses only the existing
status endpoint. On failure the command prints no raw exception or credentials.
"""

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_field")
    return result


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
    import check_office_room_read as check
    import office_site as site
    from provision_office_lamp_credentials import require_private_paths

    data = site.DATA
    folder = data / "read-profile"
    pointer = data / "enrolled.json"
    active = data / "status.json"
    require_private_paths([data, folder, pointer, active, binding.parent, binding])
    profile_path = Path(_load(pointer)["profile"])
    if profile_path.parent != folder or profile_path.resolve(strict=True) != profile_path:
        raise ValueError("unexpected_profile")
    require_private_paths([profile_path])
    profile, status, employee = map(_load, (profile_path, active, binding))
    leaf = profile["status_key_file"]
    if not leaf or Path(leaf).name != leaf or folder / leaf != Path(status["status_key_file"]):
        raise ValueError("unexpected_registration")
    key = folder / leaf
    require_private_paths([key])
    if "grant_lifetime" in status and any(
        status.get(k) != v for k, v in site.durable_binding(profile_path, profile).items()
    ):
        raise ValueError("changed_approval")
    checks = check.check_registration(profile, status, employee, key.read_bytes().strip())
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
    fingerprint = tuple(
        hashlib.sha256(p.read_bytes()).digest() for p in (pointer, profile_path, active, binding, key)
    )
    return proc.pid, proc.create_time(), fingerprint, status, employee


def observe(room, binding):
    _key(room)
    initial = registration(binding)
    status, employee = initial[-2:]
    expected = _members(status)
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
    if registration(binding) != initial:
        raise ValueError("registration_changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", required=True, help="Operator-supplied alias for this one enrollment")
    parser.add_argument("--binding", type=Path, required=True)
    args = parser.parse_args()
    try:
        base = Path(os.environ["LOCALAPPDATA"]) / "MossWork Office Gateway"
        if Path(sys.executable).resolve() != (base / "runtime/python.exe").resolve(strict=True):
            raise ValueError("require_field_runtime")
        sys.path[:0] = [str(base / "scripts"), str(base / "src")]
        doc = observe(args.room, args.binding.absolute())
        payload = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except Exception as error:
        print("Catalog unavailable (" + type(error).__name__ + ")", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
