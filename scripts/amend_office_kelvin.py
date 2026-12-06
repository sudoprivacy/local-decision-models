"""Review and issue an additive Kelvin amendment to a finite, active employee grant."""

import argparse
import ctypes
import hashlib
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from enroll_office_actuators import enrolled_site, live_catalog
from enroll_office_lamp import save_once
from lamp_score_receipt import valid_property_value
from provision_office_lamp_credentials import require_private_paths
from site_lamp_status import registered_gateway_reader
from site_property_turn import node_properties, property_policy, revision_path, validate_property_policy


KELVIN = "color_temperature_kelvin"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def witnessed_values(raw, lamp):
    events = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if len(events) < 4:
        raise ValueError("Incomplete independent lamp observation")
    matched, start, *changes, end = events
    times = [datetime.fromisoformat(e["utc"].replace("Z", "+00:00")) for e in events]
    if any(t.utcoffset() is None for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Independent observations must have ordered timestamps with time zones")
    other = start.get("other_lamps")
    if (matched.get("event") != "matched" or matched.get("field_kelvin") is not True
            or matched.get("start_state_known") is not True
            or type(other) is not int or other < 0 or type(matched.get("lights")) is not int
            or matched["lights"] != other + 1
            or start.get("event") != "read_target" or type(start.get("matches")) is not int or start["matches"] != 1
            or any(e.get("name") != lamp for e in [start, *changes, end])
            or type(start.get("power")) is not bool
            or not valid_property_value("brightness_percent", start.get("baseline_brightness"))
            or not valid_property_value(KELVIN, start.get("baseline_ct"))
            or end.get("event") != "independent_restored" or end.get("restored") is not True
            or end.get("power") is not start["power"] or not valid_property_value(KELVIN, end.get("baseline_ct"))
            or end["baseline_ct"] != start["baseline_ct"]):
        raise ValueError("Independent lamp identity, restoration or baseline differs")
    if any(e.get("event") != "independent_kelvin" or type(e.get("other_lamps")) is not int
           or e["other_lamps"] != other
           or not valid_property_value(KELVIN, e.get("goal")) for e in changes):
        raise ValueError("Expected individually witnessed Kelvin observations")
    return start, sorted({start["baseline_ct"], *(e["goal"] for e in changes)})


def proposal(previous, config, scope, target, start, state, values):
    validate_property_policy(config, previous)
    if {k: v for k, v in previous.items() if k != "properties"} != scope:
        raise ValueError("The current grant and active employee profile differ")
    if (state != {"p": start["power"], "l": start["baseline_brightness"], "ct": start["baseline_ct"]}
            or target["baseline"] != state["ct"]):
        raise ValueError("The target has not returned to the witnessed baseline")
    rows = list(previous["properties"])
    for i, row in enumerate(rows):
        if (row["node_id"], row["property"]) != (target["node_id"], KELVIN):
            continue
        if any(row[k] != v for k, v in target.items() if k != "baseline"):
            raise ValueError("The previously approved lamp identity has changed")
        rows[i] = {**row, "values": row["values"] + sorted(set(values) - set(row["values"]))}
        break
    else:
        rows.append({**target, "physical_target_confirmed": True, "manual_control": "app", "values": values})
    result = validate_property_policy(config, {**previous, "properties": rows})
    if previous == result:
        raise ValueError("All witnessed values already belong to this grant")
    return result


def run(site, root, profile, witness, lamp, previous_sha, review_sha=None):
    if not re.fullmatch(r"[a-f0-9]{64}", previous_sha):
        raise ValueError("Expected the current policy SHA-256")
    data = site.DATA
    pointer, running = data / "enrolled.json", data / "turn.json"
    path = root / "properties" / "policy.private.json"
    require_private_paths([data, pointer, running, root, path.parent, path, witness])
    if Path(json.loads(pointer.read_bytes())["profile"]) != profile:
        raise ValueError("Select the active employee profile")
    status, config, scope, profile_sha = enrolled_site(data, profile, "properties")
    profile_bytes = profile.read_bytes()
    profile_doc = json.loads(profile_bytes)
    if digest(profile_bytes) != profile_sha:
        raise ValueError("Employee profile changed")
    reader = registered_gateway_reader(status)
    catalog, _ = live_catalog(status, "properties", reader)
    matches = [r for r in catalog if r["property"] == KELVIN and r["name"] == lamp]
    if len(matches) != 1:
        raise ValueError("Expected one enrolled lamp with this gateway name")
    target = matches[0]
    if (target["room_id"] != status["room_id"] or
            (target["node_id"] != status["node_id"] and
             target["label"] not in profile_doc["control"].get("additional_lamps", []))):
        raise ValueError("The lamp is outside the active room lamp controls")
    raw = witness.read_bytes()
    start, values = witnessed_values(raw, lamp)
    if sum(r["property"] == KELVIN for r in catalog) != 1 + start["other_lamps"]:
        raise ValueError("Witness and active lamp inventories differ")
    state = node_properties(reader, target)
    active = site.validated_configs(profile)["turn"]
    if active != json.loads(running.read_bytes()) or active["property_policy_sha256"] != previous_sha:
        raise ValueError("Select the running service's current property policy")
    previous = property_policy(active)
    proposed = proposal(previous, config, scope, target, start, state, values)
    base_sha = active.get("property_base_sha256", previous_sha)
    record = dict(base_sha256=base_sha, previous_sha256=previous_sha, profile_sha256=profile_sha,
                  witness_sha256=digest(raw), policy=proposed)
    # The deployed issuer's save_once serializes with the standard json.dumps defaults.
    new_sha = digest(json.dumps(record).encode())
    former_values = next((r["values"] for r in previous["properties"]
                          if (r["node_id"], r["property"]) == (target["node_id"], KELVIN)), [])
    added_values = sorted(set(values) - set(former_values))
    review = dict(previous_values=former_values, added_values=added_values, profile_sha256=profile_sha, previous_policy_sha256=previous_sha,
                  policy_sha256=new_sha, witness_sha256=digest(raw), target=target,
                  witnessed_values=values, actor=scope["actor"], thread=scope["thread"],
                  gateway_identity=scope["gateway_identity"], expires_at=scope["expires_at"])
    review_bytes = canonical(review)
    reviewed = digest(review_bytes)
    receipt = path.with_name(f"kelvin-review-{reviewed}.private.json")
    summary = dict(review_sha256=reviewed, review=receipt.name, previous_policy_sha256=previous_sha,
                   policy_sha256=new_sha, expires_at=scope["expires_at"], values=values,
                   added_values=added_values, device_commands_sent=0)
    if os.path.lexists(receipt):
        require_private_paths([receipt])
    if review_sha is None:
        site.write_immutable(receipt, review_bytes)
        require_private_paths([receipt])
        return dict(summary, status="review_ready")
    require_private_paths([receipt])
    if reviewed != review_sha or receipt.read_bytes() != review_bytes:
        raise ValueError("The confirmed review differs from this proposal")
    if digest(path.read_bytes()) != base_sha or time.time() >= scope["expires_at"]:
        raise ValueError("The original grant changed or expired")
    revision = revision_path(path, new_sha)
    if os.path.lexists(revision):
        require_private_paths([revision])
    save_once(revision, record, readable_policy=True)
    require_private_paths([revision])
    if digest(revision.read_bytes()) != new_sha:
        raise ValueError("Issued revision does not match the review")
    candidate_doc = {**profile_doc, "property_control": {**profile_doc["property_control"],
                                                         "amendment_sha256": new_sha}}
    candidate_bytes = canonical(candidate_doc)
    candidate = profile.with_name(f"property-amendment-{digest(candidate_bytes)}.json")
    if os.path.lexists(candidate):
        require_private_paths([candidate])
    site.write_immutable(candidate, candidate_bytes)
    require_private_paths([candidate])
    if site.validated_configs(candidate)["turn"]["property_policy_sha256"] != new_sha:
        raise ValueError("The installed service does not support this policy revision")
    return dict(summary, status="issued", profile=str(candidate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["review", "issue"])
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--lamp", required=True)
    parser.add_argument("--previous-policy-sha256", required=True)
    parser.add_argument("--review-sha256")
    args = parser.parse_args()
    if (args.phase == "issue") != bool(args.review_sha256):
        parser.error("Only issue requires the administrator-confirmed --review-sha256")
    if os.name != "nt" or not ctypes.windll.shell32.IsUserAnAdmin():
        raise PermissionError("Use the elevated office deployment administrator")
    import office_site as site

    with site.installation_lock():
        return run(site, Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels",
                   args.profile.absolute(), args.witness.absolute(), args.lamp,
                   args.previous_policy_sha256, args.review_sha256)


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=True))
