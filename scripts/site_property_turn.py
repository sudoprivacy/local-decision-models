"""Apply a signed employee request to one commissioned indicator or lamp property."""

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from lamp_score_receipt import open_kelvin_command, policy_context, valid_property_value, verify_property
from site_channel_turn import TYPES, contact_values, observed_node_turn, write_contact
from site_lamp_status import registered_reader


WIRES = {"backlight_on": "0-blp", "brightness_percent": "l", "color_temperature_kelvin": "ct"}


def revision_path(base, revision):
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("Invalid property revision SHA-256")
    return base.with_name(f"revision-{revision}.private.json")


def property_policy_path(config):
    folder = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels/properties"
    if "property_registration" not in config:
        return folder / "policy.private.json"
    parent = config["property_registration"]
    if not isinstance(parent, str) or not re.fullmatch("[0-9a-f]{64}", parent) or parent != config.get("approval_digest"):
        raise ValueError("Property registration must identify the original employee room")
    return folder / f"room-{parent}.private.json"


def permitted_value(row, value):
    if not valid_property_value(row["property"], value):
        return False
    if row.get("use_device_range") is True:
        return True
    return value in row["values"]


def property_policy(config):
    base = property_policy_path(config)
    raw = base.read_bytes()
    base_sha = hashlib.sha256(raw).hexdigest()
    expected = config["property_policy_sha256"]
    if "property_base_sha256" in config:
        if base_sha != config["property_base_sha256"]:
            raise PermissionError("The original property grant has changed")
        raw = revision_path(base, expected).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise PermissionError("Device property revision changed")
        record = json.loads(raw)
        if record["base_sha256"] != base_sha:
            raise PermissionError("Device property revision belongs to another grant")
        return validate_property_policy(config, record["policy"])
    if base_sha != expected:
        raise PermissionError("Device property policy changed")
    return validate_property_policy(config, json.loads(raw))


def validate_property_policy(config, policy):
    from ldm.site_approval import approval_active

    durable = "property_registration" in config
    if durable:
        active = (approval_active(config) and config.get("grant_lifetime") == "until_revoked"
                  and config["property_registration"] == config.get("approval_digest") == policy.get("parent_approval_sha256")
                  and "expires_at" in policy and policy["expires_at"] is None)
    else:
        expiry = policy.get("expires_at")
        active = (type(expiry) in (float, int) and math.isfinite(expiry)
                  and type(config.get("expires_at")) in (float, int) and time.time() < min(expiry, config["expires_at"]))
    if (any(policy[k] != config[k] for k in ("actor", "thread")) or not active
            or not isinstance(policy["gateway_identity"], str) or not policy["gateway_identity"]
            or not isinstance(policy["properties"], list) or not 1 <= len(policy["properties"]) <= 64):
        raise PermissionError("Invalid employee property enrollment")
    for source, dest in (("web_key", "web_key"), ("web_score_key", "property_web_score_key")):
        key = Path(config[dest + "_file"]).read_bytes().strip()
        if len(key) < 32 or hashlib.sha256(key).hexdigest() != policy[source + "_sha256"]:
            raise PermissionError("Property policy credential differs")
    identities, aliases = set(), set()
    for row in policy["properties"]:
        prop, pt = row["property"], row["product_type"]
        values = row.get("values")
        if row.get("use_device_range") is True:
            valid_values = durable and "values" not in row
        else:
            valid_values = (isinstance(values, list) and 2 <= len(values) <= 101
                            and all(valid_property_value(prop, v) for v in values) and len(set(values)) == len(values))
        if (type(pt) is not int or not (prop == "backlight_on" and pt in TYPES
                                       or prop in ("brightness_percent", "color_temperature_kelvin") and pt == 3)
                or type(row["node_id"]) is not int or not 0 < row["node_id"] < 2**64
                or type(row["room_id"]) is not int or row["room_id"] < 0
                or any(not isinstance(row[k], str) or not 1 <= len(row[k]) <= 50
                       or row[k].strip() != row[k] or not row[k].isprintable() for k in ("label", "name"))
                or row["physical_target_confirmed"] is not True or row["manual_control"] not in (("app", "wall", "commissioned_device") if durable else ("app", "wall"))
                or not valid_values):
            raise PermissionError("Invalid property target or allowed values")
        if pt in TYPES:
            channels = row.get("node_channels")
            if (row["name"] != row["label"] or not isinstance(channels, list) or not channels
                    or not all(type(ch) is int and 1 <= ch <= TYPES[pt][2] for ch in channels)
                    or channels != sorted(set(channels)) or (pt == 7 and channels != [1, 2])):
                raise PermissionError("Invalid indicator channel inventory")
        if (row["node_id"], prop) in identities or (row["name"], prop) in aliases:
            raise PermissionError("Ambiguous device property target")
        identities.add((row["node_id"], prop))
        aliases.add((row["name"], prop))
    return policy


def node_properties(reader, row):
    nodes = reader.query("gateway_get.node", row["node_id"])
    if len(nodes) != 1:
        raise ValueError("Ambiguous property target")
    node = nodes[0]
    if (type(node.get("id")) is not int or node["id"] != row["node_id"] or node.get("nt", 2) != 2
            or node.get("pt") != row["product_type"] or node.get("o") is not True
            or not isinstance(node.get("params"), dict)):
        raise ValueError("Property target changed or is offline")
    params = node["params"]
    if row["product_type"] in TYPES:
        if type(params.get("0-blp")) is not bool:
            raise ValueError("Missing indicator state")
        return {**contact_values(node, row), "0-blp": params["0-blp"]}
    if (node.get("n") != row["name"] or type(params.get("p")) is not bool
            or not valid_property_value("brightness_percent", params.get("l"))
            or not valid_property_value("color_temperature_kelvin", params.get("ct"))):
        raise ValueError("Lamp identity or state changed")
    return {k: params[k] for k in ("p", "l", "ct")}


def kelvin_plan(config, request, context, initial=None):
    # A replay must never re-open a lamp after an employee has restored it.
    key = json.dumps([request[k] for k in ("actor", "thread", "message")])
    with closing(sqlite3.connect(config["ledger"], timeout=15)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS kelvin_plans (
            message TEXT PRIMARY KEY, context TEXT NOT NULL, initial TEXT NOT NULL)""")
        prior = db.execute("SELECT context,initial FROM kelvin_plans WHERE message=?", (key,)).fetchone()
        if prior:
            if json.loads(prior[0]) != context:
                raise PermissionError("Employee turn already bound to another request")
            return json.loads(prior[1]), False
        if initial is None:
            raise PermissionError("Compound setting requires its initial field observation")
        db.execute("INSERT INTO kelvin_plans VALUES (?,?,?)", (key, json.dumps(context), json.dumps(initial)))
        return initial, True


def property_turn(config, request, still_enrolled, *, connect=registered_reader, send=write_contact,
                  prepare_kelvin=False):
    if (not isinstance(request, dict) or set(request) != {"actor", "thread", "message", "text", "advice"}
            or any(request[k] != config[k] for k in ("actor", "thread"))
            or not isinstance(request["message"], str) or not 1 <= len(request["message"]) <= 200
            or not isinstance(request["text"], str) or not still_enrolled()):
        raise PermissionError("Request outside device property enrollment")
    policy = property_policy(config)
    context = policy_context(request["actor"], request["thread"], request["message"], request["text"],
                             config["property_policy_sha256"])
    key = config["property_web_score_key_file"]

    def verified():
        return verify_property(key, request["advice"], context, request["text"])

    try:
        advice = verified()
    except (TypeError, ValueError) as exc:
        raise PermissionError("Invalid device property decision") from exc
    prop, goal = advice["property"], advice["goal"]
    row = next((r for r in policy["properties"] if (r["label"], r["name"], r["property"]) ==
                (advice["target"], advice["name"], prop)), None)
    if row is None or not permitted_value(row, goal) or not permitted_value(row, advice["before"]):
        raise PermissionError("Target or restoration value is outside device property enrollment")
    binding = {**row, "gateway_identity": policy["gateway_identity"], "interface": config.get("interface")}
    result = dict(environment=config["environment"], message=request["message"], label=row["label"],
                  property=prop, requested_value=goal, executed=False, model_action=advice["model_action"],
                  model_ms=advice["inference_ms"])
    compound = advice.get("same_lamp_open") is True
    if prop == "color_temperature_kelvin" and "kelvin_literal" not in advice:
        # Only the legacy receipt identifies its operation through the original text.
        compound = open_kelvin_command(request["text"]) is not None
    initial = None
    if prepare_kelvin:
        if not compound:
            raise PermissionError("Expected an explicit named open and color temperature")
        state = node_properties(connect(binding), binding)
        if state["ct"] != advice["before"] or not still_enrolled():
            return {**result, "status": "state_changed"}
        initial, created = kelvin_plan(config, request, context, state)
        return {**result, "status": "prepared" if created else "already_prepared", "initial": initial}
    if compound:
        initial, _ = kelvin_plan(config, request, context)

    def current_state(endpoint, device):
        state = node_properties(endpoint, device)
        if device["product_type"] == 3 and state["p"] is not True:
            raise ValueError("Adjust an illuminated lamp; a property request must not switch its power")
        if initial is not None and state["l"] != initial["l"]:
            raise ValueError("Lamp brightness changed during the compound request")
        return state

    def grant():
        return still_enrolled() and property_policy(config) == policy and bool(verified())

    def check_before(current):
        if current != advice["before"]:
            return "state_changed"
        if initial is not None and current != initial["ct"]:
            return "state_changed"

    return observed_node_turn(config, binding, request, context, WIRES[prop], goal, result, connect,
                              send, current_state, grant, check_before, property_turn=True)
