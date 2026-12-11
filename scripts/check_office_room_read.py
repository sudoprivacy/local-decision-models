"""Diagnose the native employee room's initial read on the installed Windows host."""

import argparse
import hmac
import http.client
import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from ldm.site_approval import approval_active

sys.path.append(str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))


def check_registration(profile, status, employee, key):
    web = employee.get("status") or {}
    secret = web.get("service_key")
    rows = status.get("read_nodes")
    return {
        "profile_matches_saved_status_config": all(
            profile.get(k) == status.get(k) for k in ("actor", "thread", "expires_at", "grant_lifetime", "read_nodes")
        ) and all(profile["target"].get(k) == status.get(k) for k in (
            "gateway_identity", "room_id", "node_id", "product_type"
        )) and (profile.get("ports") or {}).get("status", 18774) == status.get("port"),
        "actor_matches": bool(status.get("actor")) and employee.get("actor") == status["actor"],
        "thread_matches": bool(status.get("thread")) and employee.get("thread") == status["thread"],
        "room_has_read_targets": isinstance(rows, list) and bool(rows),
        "approval_active_on_disk": approval_active(status),
        "read_credential_matches": isinstance(secret, str) and len(key) >= 32 and hmac.compare_digest(secret.encode(), key),
        "read_endpoint_matches": web.get("host") in ("127.0.0.1", "localhost")
        and type(web.get("port")) is int and web["port"] == status.get("port"),
    }


def probe(employee, status, scene=None):
    # Use only the registered, owner-checked loopback status listener. No redirects.
    request_id = uuid.uuid4().hex
    body = {"actor": employee["actor"], "thread": employee["thread"], "request_id": request_id}
    connection = http.client.HTTPConnection("127.0.0.1", status["port"], timeout=25)
    started = time.time()
    try:
        endpoint = "/room-observation" if scene is None else "/room-property-observation"
        connection.request("POST", endpoint, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": "Bearer " + employee["status"]["service_key"],
        })
        response = connection.getresponse()
        result = {"read_http": response.status, "fresh_registered_room": False}
        if response.status != 200:
            return result
        raw = response.read(65537)
        if len(raw) > 65536:
            return result
        receipt = json.loads(raw)
        stamp = datetime.fromisoformat(receipt["observed_at"])
        devices = receipt["devices"]
        expected = {(r["label"], r["product_type"]) for r in status["read_nodes"]}
        if (stamp.utcoffset() is not None and started - 0.001 <= stamp.timestamp() <= time.time()
                and receipt["request_id"] == request_id and isinstance(devices, list)
                and len(devices) == len(expected) == len(status["read_nodes"])
                and {(row["label"], row["product_type"]) for row in devices} == expected):
            result.update(fresh_registered_room=True, read_targets=len(devices), observed_at=stamp.isoformat())
            if scene is not None:
                from office_scene_plan import prepare

                plan = prepare(scene, status, employee, receipt)
                counts = {}
                for member, current in zip(plan["members"], plan["observations"], strict=True):
                    family = counts.setdefault(member["property"], {"targets": 0, "needs_change": 0})
                    family["targets"] += 1
                    family["needs_change"] += int(member["goal"] != current)
                result.update(scene_revision=plan["revision"], scene_members=counts)
        return result
    finally:
        connection.close()


def diagnose(binding_path, report, scene=None):
    # Import the installed service's process matching and private-file validators.
    import office_site as site
    from provision_office_lamp_credentials import require_private_paths

    data = site.DATA
    folder = data / "read-profile"
    pointer = data / "enrolled.json"
    active_config = data / "status.json"
    report["stage"] = "installed_registration"
    require_private_paths([data, folder, pointer, active_config, binding_path.parent, binding_path])
    profile_path = Path(json.loads(pointer.read_bytes())["profile"])
    if profile_path.parent != folder or profile_path.resolve(strict=True) != profile_path:
        raise ValueError("Unexpected enrollment")
    require_private_paths([profile_path])
    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    status = json.loads(active_config.read_bytes())
    employee = json.loads(binding_path.read_bytes())
    report["stage"] = "expected_read_credential"
    filename = profile["status_key_file"]
    if Path(filename).name != filename or not filename:
        raise ValueError("Unexpected credential filename")
    key_path = folder / filename
    if key_path != Path(status["status_key_file"]):
        report["read_credential_file_matches"] = False
        return
    require_private_paths([key_path])
    report["stage"] = "registration_checks"
    if "grant_lifetime" in status and any(
            status.get(k) != v for k, v in site.durable_binding(profile_path, profile).items()):
        report["approval_file_matches"] = False
        return
    checks = check_registration(profile, status, employee, key_path.read_bytes().strip())
    proc = site.owned("status")
    checks["installed_process_listening"] = bool(proc and site.listening(proc, status["port"]))
    report.update(checks)
    if proc:
        newest = max(active_config.stat().st_mtime, key_path.stat().st_mtime)
        report["config_or_key_newer_than_process"] = newest > proc.create_time()
    if all(checks.values()):
        report["stage"] = "live_room_read"
        report.update(probe(employee, status, scene))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True, help="The active native employee binding")
    parser.add_argument("--scene-file", type=Path, help="Resolve a site-authored scene against a fresh room read")
    args = parser.parse_args()
    report = {"device_commands_sent": 0}
    try:
        scene = None
        if args.scene_file:
            scene = json.loads(args.scene_file.read_text(encoding="utf-8-sig"))
            if not isinstance(scene, dict):
                raise ValueError("Expected a scene object")
        diagnose(args.binding.absolute(), report, scene)
    except (KeyError, ValueError, TypeError, OSError, AttributeError, ImportError, http.client.HTTPException) as exc:
        report["error_type"] = type(exc).__name__
    print(json.dumps(report))
    return 0 if report.get("fresh_registered_room") and (not args.scene_file or report.get("scene_revision")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
