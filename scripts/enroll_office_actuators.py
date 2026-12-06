"""Prepare and issue Windows site policies from registered devices and an administrator's field review."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from enroll_office_lamp import save_once
from provision_office_lamp_credentials import require_private_paths
from site_channel_turn import TYPES, contact_values, validate_channel_policy
from site_curtain_turn import observation, validate_curtain_policy
from site_lamp_status import registered_gateway_reader
from site_property_turn import WIRES, node_properties, validate_property_policy

from ldm.contracts import DomainError


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def enrolled_site(data, profile, kind):
    folder = data / "read-profile"
    status_file = data / "status.json"
    if profile.parent != folder or profile.resolve(strict=True) != profile:
        raise ValueError("Select a staged profile in the enrolled site's read-profile directory")
    require_private_paths([data, folder, profile, status_file])
    raw = profile.read_bytes()
    doc, status = json.loads(raw), json.loads(status_file.read_bytes())
    if (
        doc["schema_version"] != 1
        or any(doc[key] != status[key] for key in ("actor", "thread", "read_nodes"))
        or doc["target"] != {k: status[k] for k in ("gateway_identity", "room_id", "node_id", "product_type")}
        or not all(
            type(d["expires_at"]) in (int, float)
            and math.isfinite(d["expires_at"])
            and time.time() < d["expires_at"]
            for d in (doc, status)
        )
    ):
        raise ValueError("The staged profile must match the current read enrollment")
    config = {k: status[k] for k in ("actor", "thread")}
    config["expires_at"] = min(doc["expires_at"], status["expires_at"])
    family = {"channels": "channel", "curtain": "curtain", "properties": "property"}[kind]
    section = doc[family + "_control"]
    names = ["web_key", "web_score_key"] if kind != "curtain" else ["web_key", "model_key", "owner_token"]
    if kind == "curtain" and "web_score_key_file" in section:
        names.append("web_score_key")
    filenames = [doc["status_key_file"], *(section[k + "_file"] for k in names)]
    if not all(
        isinstance(n, str) and re.fullmatch(r"[a-zA-Z0-9_-]+\.key", n) and not os.path.isreserved(n)
        for n in filenames
    ):
        raise ValueError("Expected local credential filenames")
    paths = [folder / n for n in filenames]
    if paths[0] != Path(status["status_key_file"]):
        raise ValueError("Status credential differs from the active site")
    require_private_paths(paths)
    secrets = [p.read_bytes().strip() for p in paths]
    if min(map(len, secrets)) < 32 or len(set(secrets)) != len(paths):
        raise ValueError("Expected distinct enrolled credentials")
    policy = {**config, "gateway_identity": status["gateway_identity"]}
    for name, path, secret in zip(names, paths[1:], secrets[1:], strict=True):
        setting = (
            family + "_" + name if name == "web_score_key" else name
        )
        config[setting + "_file"] = str(path)
        policy[name + "_sha256"] = digest(secret)
    return status, config, policy, digest(raw)


def live_catalog(status, kind, reader):
    topology = reader.query("gateway_get.topology")
    catalog = []
    position = None
    types = {"channels": TYPES, "curtain": {6}, "properties": {3, *TYPES}}[kind]
    for binding in status["read_nodes"]:
        pt = binding["product_type"]
        if pt not in types:
            continue
        node = binding["node_id"]
        matches = [r for r in topology if r.get("nt") == 2 and r.get("id") == node]
        if len(matches) != 1 or matches[0].get("roomid") != binding["room_id"]:
            raise ValueError("A registered device has moved or is ambiguous")
        if kind == "properties" and pt == 3:
            name = matches[0].get("n")
            if not isinstance(name, str) or not name or sum(
                r.get("nt") == 2 and r.get("n") == name for r in topology
            ) != 1:
                raise ValueError("A registered lamp needs a unique topology name")
            row = {**binding, "name": name}
            state = node_properties(reader, row)
            for prop in ("brightness_percent", "color_temperature_kelvin"):
                catalog.append({**row, "property": prop, "baseline": state[WIRES[prop]]})
            continue
        if kind == "curtain":
            state = observation(reader, node)
            if state["position"] != state["target"]:
                raise ValueError("Wait until the calibrated curtain has reached its target")
            position = state["position"]
            catalog.append(dict(binding))
            continue
        rows = reader.query("gateway_get.node", node)
        if len(rows) != 1 or not isinstance(rows[0].get("params"), dict):
            raise ValueError("Cannot identify contact channels")
        _, wire, limit = TYPES[pt]
        numbers = [i for i in range(1, limit + 1) if f"{i}-{wire}" in rows[0]["params"]]
        if not numbers or (pt == 7 and numbers != [1, 2]):
            raise ValueError("Incomplete channel inventory")
        row = {**binding, "node_channels": numbers}
        contact_values(rows[0], row)
        if kind == "properties":
            baseline = rows[0]["params"].get("0-blp")
            if type(baseline) is bool:
                catalog.append({**row, "property": "backlight_on", "baseline": baseline,
                                "name": row["label"]})
        else:
            catalog.extend({**row, "channel": i} for i in numbers)
    if not catalog or (kind == "curtain" and len(catalog) != 1):
        raise ValueError("Expected enrolled targets for this device family")
    return catalog, position


def reviewed_policy(kind, policy, config, catalog, position, review):
    rows = []
    for target, item in zip(catalog, review, strict=True):
        fields = {
            "physical_target_confirmed",
            "manual_control",
            {"channels": "load", "curtain": "positions", "properties": "values"}[kind],
        }
        if set(item) != set(target) | fields or any(item[k] != v for k, v in target.items()):
            raise ValueError("Reviewed targets differ from the live inventory")
        if type(item["physical_target_confirmed"]) is not bool:
            raise ValueError("The physical target review is incomplete")
        if not item["physical_target_confirmed"]:
            continue
        rows.append({**target, **{key: item[key] for key in fields}})
    if not rows:
        raise ValueError("No physically confirmed target in the field review")
    if kind == "channels":
        return validate_channel_policy(config, {**policy, "contacts": rows})
    if kind == "properties":
        if any(not isinstance(row["values"], list) or row["baseline"] not in row["values"] for row in rows):
            raise ValueError("Allowed property values must include the observed restoration value")
        return validate_property_policy(config, {**policy, "properties": rows})
    (row,) = rows
    if not isinstance(row["positions"], list) or position not in row["positions"]:
        raise ValueError("Approved positions must include the current position for restoration")
    return validate_curtain_policy(config, {**policy, **row, "property": "tp"})


def archive_expired_policy(path, previous_digest, approved):
    """Archive an expired grant before issuing an otherwise identical, freshly reviewed one."""
    if not re.fullmatch(r"[0-9a-f]{64}", previous_digest):
        raise ValueError("Expected the SHA-256 of the previous actuator policy")
    archive = path.with_name(f"expired-{previous_digest}.private.json")
    previous = archive if os.path.lexists(archive) else path
    require_private_paths([previous])
    raw = previous.read_bytes()
    if digest(raw) != previous_digest:
        raise ValueError("The previous actuator policy differs from the selected revision")
    old = json.loads(raw)
    expiry = old.get("expires_at")
    if type(expiry) not in (float, int) or not math.isfinite(expiry) or expiry > time.time():
        raise ValueError("Only an expired actuator grant can be renewed")
    if {**old, "expires_at": approved["expires_at"]} != approved:
        raise ValueError("Renewal requires the same employee, device, credentials and scope")
    if previous == path:
        # On Windows rename cannot replace an existing archive. A concurrent retry
        # can finish the same reviewed issuance through save_once below.
        try:
            path.rename(archive)
        except (FileExistsError, FileNotFoundError):
            pass
        require_private_paths([archive])
        if digest(archive.read_bytes()) != previous_digest:
            raise ValueError("Could not confirm the archived actuator policy")


def load_contact_survey(path, expected_digest, gateway_identity, catalog):
    raw = path.read_bytes()
    if digest(raw) != expected_digest:
        raise ValueError("Contact survey differs from the reviewed SHA-256")
    survey = json.loads(raw)
    if (not isinstance(survey, dict) or type(survey.get("schema_version")) is not int
            or survey["schema_version"] != 1 or survey.get("gateway_identity") != gateway_identity):
        raise ValueError("Contact survey belongs to a different gateway or format")
    rows = survey.get("contacts")
    if not isinstance(rows, list):
        raise ValueError("Expected a list of surveyed contacts")
    identity = ("room_id", "node_id", "product_type", "channel")
    review_fields = ("physical_target_confirmed", "manual_control", "load")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or any(type(row.get(k)) is not int for k in identity):
            raise ValueError("Expected exact integer contact identifiers")
        if "label" not in row or any(k not in row for k in review_fields):
            raise ValueError("Missing field review information")
        key = tuple(row[k] for k in identity)
        if key in indexed:
            raise ValueError("Duplicate contact in field survey")
        indexed[key] = row
    targets = []
    for live in catalog:
        row = indexed.pop(tuple(live[k] for k in identity), None)
        if row is None or row["label"] != live["label"]:
            raise ValueError("A reviewed contact is missing or has changed")
        targets.append({**live, **{k: row[k] for k in review_fields}})
    if indexed:
        raise ValueError("A reviewed contact is no longer in the registered inventory")
    return targets


def commission(data, root, profile, kind, issue=False, previous_digest=None, contact_survey=None):
    if previous_digest is not None and (kind not in ("curtain", "channels", "properties") or not issue):
        raise ValueError("An expired-policy revision requires reviewed actuator renewal")
    status, config, policy, revision = enrolled_site(data, profile, kind)
    catalog, position = live_catalog(status, kind, registered_gateway_reader(status))
    if contact_survey is not None and (kind != "channels" or not issue):
        raise ValueError("A field survey is only accepted when issuing a contact policy")
    stamp = {
        "kind": kind,
        "profile_sha256": revision,
        "inventory_sha256": digest(json.dumps(catalog, sort_keys=True).encode()),
    }
    review = profile.parent / f"{kind}-{revision[:12]}-{stamp['inventory_sha256'][:12]}.review.private.json"
    if os.path.lexists(review):
        require_private_paths([review])
    if not issue:
        if not review.exists():
            items = [
                {
                    **row,
                    "physical_target_confirmed": False,
                    "manual_control": None,
                    **{"channels": {"load": None}, "curtain": {"positions": []}, "properties": {"values": []}}[kind],
                }
                for row in catalog
            ]
            info = {"position_at_prepare": position} if kind == "curtain" else {}
            save_once(review, {**stamp, **info, "targets": items}, pretty=True)
        require_private_paths([review])
        return {"review": review.name, "targets": len(catalog), "device_commands_sent": 0}
    if contact_survey is not None:
        source, survey_digest = contact_survey
        targets = load_contact_survey(source, survey_digest, status["gateway_identity"], catalog)
        # Keep a separate immutable copy; preserve any pending per-site edits in the original review.
        if review.exists():
            existing = json.loads(review.read_bytes())
            if any(existing.get(k) != v for k, v in stamp.items()):
                raise ValueError("The existing review belongs to a different profile or inventory")
            for old, target in zip(existing["targets"], targets, strict=True):
                if any(old.get(k) != target[k] for k in ("room_id", "node_id", "product_type", "label", "channel", "node_channels")):
                    raise ValueError("The existing review identifies a different contact")
                if (old.get("physical_target_confirmed") is not False or old.get("load") is not None
                        or old.get("manual_control") is not None) and old != target:
                    raise ValueError("Field survey conflicts with an existing contact review")
        reviewed_policy(kind, policy, config, catalog, position, targets)
        review = review.with_name(f"channels-{revision}-{survey_digest}.issued-review.private.json")
        if os.path.lexists(review):
            require_private_paths([review])
        save_once(review, {**stamp, "targets": targets}, pretty=True)
        require_private_paths([review])
    doc = json.loads(review.read_bytes())
    expected_fields = set(stamp) | {"targets"}
    if kind == "curtain":
        expected_fields.add("position_at_prepare")
    if set(doc) != expected_fields or any(doc[k] != v for k, v in stamp.items()):
        raise ValueError("Field review belongs to a different profile or inventory")
    approved = reviewed_policy(kind, policy, config, catalog, position, doc["targets"])
    require_private_paths([root])
    folder = root / kind
    folder.mkdir(exist_ok=True)
    require_private_paths([folder])
    path = folder / "policy.private.json"
    if os.path.lexists(path):
        require_private_paths([path])
    if previous_digest is not None:
        archive_expired_policy(path, previous_digest, approved)
    save_once(path, approved, readable_policy=True)
    require_private_paths([path])
    return {
        "policy_sha256": digest(path.read_bytes()),
        "approved": len(approved.get("contacts", approved.get("properties", [approved]))),
        "device_commands_sent": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "issue", "renew-expired"])
    parser.add_argument("kind", choices=["curtain", "channels", "properties"])
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--previous-policy-sha256")
    parser.add_argument("--contact-survey", type=Path, help="Gateway-bound, field-reviewed contact inventory")
    parser.add_argument("--survey-sha256", help="SHA-256 of the operator-approved survey")
    args = parser.parse_args()
    if (args.phase == "renew-expired") != (args.previous_policy_sha256 is not None):
        parser.error("renew-expired requires --previous-policy-sha256")
    survey = None
    if args.contact_survey is not None or args.survey_sha256 is not None:
        if (args.phase not in ("issue", "renew-expired") or args.kind != "channels" or args.contact_survey is None
                or not re.fullmatch(r"[0-9a-f]{64}", args.survey_sha256 or "")):
            parser.error("Use the contact survey and its digest together when issuing or renewing channels")
        survey = args.contact_survey, args.survey_sha256
    if os.name != "nt" or not ctypes.windll.shell32.IsUserAnAdmin():
        raise PermissionError("An elevated office deployment administrator is required")
    from office_site import DATA, installation_lock

    with installation_lock():
        return commission(
            DATA,
            Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels",
            args.profile.absolute(),
            args.kind,
            args.phase != "prepare",
            args.previous_policy_sha256,
            survey,
        )


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except (ValueError, TypeError, OSError, KeyError, DomainError, subprocess.SubprocessError) as error:
        print(json.dumps({"enrollment": "incomplete", "reason": str(error)[:180], "device_commands_sent": 0}))
        sys.exit(1)
