"""Resolve a site-authored scene against the employee's live, registered room."""

import hashlib
import hmac
import json
import os
import re
from pathlib import Path


def catalog(policy):
    """Return only model-visible metadata and a version pinning the registered plans."""
    entries = policy.get("registered_scenes", [])
    if not isinstance(entries, list):
        raise ValueError("Invalid site scene catalog")
    visible, revisions, identities, names = [], [], set(), set()
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {"id", "name", "description", "steps", "revision"}
                or not all(isinstance(entry[k], str) and entry[k] and entry[k].isprintable()
                           and entry[k].strip() == entry[k] for k in ("id", "name", "description", "revision"))
                or not re.fullmatch("[0-9a-f]{64}", entry["revision"])
                or entry["id"] in identities or entry["name"] in names):
            raise ValueError("Invalid or ambiguous registered scene")
        identities.add(entry["id"])
        names.add(entry["name"])
        visible.append({k: entry[k] for k in ("id", "name", "description")})
        revisions.append(entry["revision"])
    wire = json.dumps([visible, revisions], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return {"revision": hashlib.sha256(wire).hexdigest(), "scenes": visible}


def site_status(policy):
    cfg = policy["status"]
    if (cfg["host"] not in ("localhost", "127.0.0.1") or policy.get("room_advice") is not True
            or policy.get("legacy_field_transport") is True):
        raise ValueError("Expected the native employee status service")
    base = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels" / "OfficeGateway"
    status = json.loads((base / "status.json").read_bytes())
    if (any(status[k] != policy[k] for k in ("actor", "thread")) or cfg["port"] != status["port"]
            or not hmac.compare_digest(Path(status["status_key_file"]).read_bytes().strip(), cfg["service_key"].encode())):
        raise ValueError("Different site registration")
    return status


def registered_plan(policy, scene_id, snapshot):
    entry, = (r for r in policy["registered_scenes"] if r["id"] == scene_id)
    recipe = {k: entry[k] for k in ("id", "name", "steps")}
    plan = prepare(recipe, site_status(policy), policy, snapshot)
    if plan["revision"] != entry["revision"]:
        raise ValueError("Scene targets changed after registration")
    return plan


def requested_plan(policy, steps, snapshot):
    if (policy.get("room_inventory_plans") is not True or not isinstance(steps, list) or not 1 <= len(steps) <= 3
            or any(not isinstance(s, dict) or set(s) != {"targets", "labels", "goal"}
                   or s["targets"] not in ("room_lamps", "room_curtains") for s in steps)):
        raise ValueError("Expected explicitly identified lamp or curtain changes")
    lamp_goals = [s["goal"] for s in steps if s["targets"] == "room_lamps"]
    if (any(type(goal) is not bool for goal in lamp_goals) or len(lamp_goals) != len(set(lamp_goals))
            or len(steps) - len(lamp_goals) > 1):
        raise ValueError("Expected distinct lamp power directions and at most one curtain goal")
    if not all(policy.get(k) for k in ("host", "port", "service_key")):
        raise ValueError("The signed employee write transport is unavailable")
    signers = []
    if any(s["targets"] == "room_lamps" for s in steps):
        signers.append(policy.get("web_score_key_file"))
    if any(s["targets"] == "room_curtains" for s in steps):
        if (not policy.get("curtain_policy_sha256") or not policy.get("curtain_web_score_key_file")
                or sum(r["product_type"] == 6 for r in snapshot["devices"]) != 1):
            raise ValueError("A directly scored curtain must have its own current signed control binding")
        signers.append(policy["curtain_web_score_key_file"])
    if any(not key or len(Path(key).read_bytes().strip()) < 32 for key in signers):
        raise ValueError("Cannot sign all submitted steps with the active employee binding")
    recipe = {"id": "employee-request", "name": "本次设备操作", "steps": steps}
    return prepare(recipe, site_status(policy), policy, snapshot)


def step_frame(meta, revision, plan, timestamp):
    steps = []
    for member, before in zip(plan["members"], plan["observations"], strict=True):
        if before != member["goal"]:
            steps.append({k: member[k] for k in ("label", "property", "channel", "goal")} | {"before": before})
    return {"scene": meta, "revision": revision, "observed_at": timestamp, "steps": steps}


def verified_actions(frame, advice):
    if (not isinstance(advice, dict) or advice.get("mode") != "advice" or advice.get("model") != "home-decision-9b"
            or advice.get("executed") is not False or advice.get("revision") != frame["revision"]
            or advice.get("scene_id") != frame["scene"]["id"] or advice.get("observed_at") != frame["observed_at"]
            or type(advice.get("inference_ms")) is not int or advice["inference_ms"] < 0
            or not isinstance(advice.get("steps"), list) or len(advice["steps"]) != len(frame["steps"])):
        raise ValueError("Unmatched scene score")
    results = {}
    for step, vote in zip(frame["steps"], advice["steps"], strict=True):
        if not isinstance(vote, dict) or set(vote) != set(step) | {"action"} or any(
                type(vote[k]) is not type(v) or vote[k] != v for k, v in step.items()):
            raise ValueError("Unmatched device or observation")
        label, prop, ch, goal = (step[k] for k in ("label", "property", "channel", "goal"))
        expected = {"power": "turn_on" if goal else "turn_off", "position_percent": "position",
                    "channel_power": "close_contact" if goal else "open_contact"}[prop]
        if vote["action"] != expected:
            raise ValueError("Model did not select the registered change")
        decision = {k: advice[k] for k in ("mode", "model", "executed", "inference_ms", "observed_at")}
        decision.update(target=label, action=vote["action"])
        if prop == "position_percent":
            decision["curtain_position"] = {"before": vote["before"], "goal": vote["goal"]}
        elif prop == "channel_power":
            decision["room_contact"] = {"channel": ch, "before": vote["before"], "goal": vote["goal"]}
        results[(label, prop, ch)] = decision
    return results


def prepare(recipe, status, employee, snapshot):
    """Return a versioned plan and independent observations; this operation never writes a device."""
    if (not isinstance(recipe, dict) or set(recipe) != {"id", "name", "steps"}
            or not all(isinstance(recipe[k], str) and recipe[k].strip() == recipe[k]
                       and recipe[k].isprintable() and recipe[k] for k in ("id", "name"))
            or not isinstance(recipe["steps"], list) or not recipe["steps"]):
        raise ValueError("Invalid scene definition")
    devices = snapshot["devices"]
    live = {d["label"]: d for d in devices}
    enrolled = {d["label"]: d for d in status["read_nodes"]}
    if (len(live) != len(devices) or len(enrolled) != len(status["read_nodes"]) or set(live) != set(enrolled)
            or any(row["product_type"] != enrolled[label]["product_type"] for label, row in live.items())):
        raise ValueError("Room inventory differs from site registration")
    plan, observations, seen = [], [], set()
    if employee.get("room_batch_control") is not True:
        raise ValueError("Room group control is not active")

    def append(label, prop, channel, goal, before):
        row = enrolled[label]
        room_id, node_id = row["room_id"], row["node_id"]
        if type(room_id) is not int or type(node_id) is not int or room_id != status["room_id"] or node_id <= 0:
            raise ValueError("Incomplete physical identity")
        address = (room_id, node_id, prop, channel)
        if live[label]["online"] is not True or address in seen or type(before) is not type(goal):
            raise ValueError("Offline, duplicated, or unreadable scene member")
        seen.add(address)
        plan.append(dict(label=label, room_id=room_id, node_id=node_id, property=prop, channel=channel, goal=goal))
        observations.append(before)

    if not isinstance(status["gateway_identity"], str) or not status["gateway_identity"].strip():
        raise ValueError("Missing registered gateway")
    for step in recipe["steps"]:
        if not isinstance(step, dict) or set(step) not in ({"targets", "goal"}, {"targets", "goal", "labels"}):
            raise ValueError("Invalid scene step")
        scope, goal = step["targets"], step["goal"]
        families = {"room_lamps": (3,), "room_curtains": (6,), "room_contacts": (7, 13)}
        if scope not in families:
            raise ValueError("Unknown scene target group")
        labels = step.get("labels", list(live))
        if "labels" in step and (not isinstance(labels, list) or not labels
                or any(not isinstance(k, str) or k not in live or live[k]["product_type"] not in families[scope]
                       for k in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Scene labels must identify distinct registered members of the requested family")
        start = len(plan)
        for label in sorted(labels):
            row = live[label]
            kind, state = row["product_type"], row["state"]
            if scope == "room_lamps" and kind == 3:
                name = row.get("display_name")
                grant = snapshot.get("lamp_bindings", {}).get(name) or {}
                handle = grant.get("target_handle")
                primary = row.get("demo_lamp") is True and enrolled[label]["node_id"] == status["node_id"]
                if (type(goal) is not bool or not name or grant.get("bound") is not True
                        or sum(r.get("display_name") == name for r in devices) != 1
                        or snapshot.get("absolute_lamp_power") is not True
                        or employee.get("room_named_lamp_control") is not True
                        or (primary and (employee.get("room_lamp_control") is not True or handle is not None))
                        or (not primary and (not isinstance(handle, str) or not re.fullmatch("[a-f0-9]{64}", handle)))):
                    raise ValueError("Unregistered lamp power operation")
                append(label, "power", None, goal, state["power"])
            elif scope == "room_curtains" and kind == 6:
                before, target = state["position_percent"], state["target_position_percent"]
                if (type(goal) is not int or not 0 <= goal <= 100 or employee.get("curtain_control") is not True
                        or not any(type(v) is int and v == goal for v in employee.get("curtain_positions", []))
                        or state.get("travel_calibrated") is not True or type(before) is not int or not 0 <= before <= 100
                        or type(target) is not int or target != before):
                    raise ValueError("Unregistered position or curtain not settled")
                append(label, "position_percent", None, goal, before)
            elif scope == "room_contacts" and kind in (7, 13):
                values = state["channel_power"]
                if (type(goal) is not bool or employee.get("channel_control") is not True
                        or not isinstance(values, dict) or not values):
                    raise ValueError("Missing contact state or registration")
                allowed = {str(n) for n in range(1, 3 if kind == 7 else 7)}
                if not values.keys() <= allowed:
                    raise ValueError("Invalid channel number")
                registered = {n for name, n in employee.get("room_batch_contacts", [])
                              if name == label and type(n) is int}
                if registered != {int(n) for n in values}:
                    raise ValueError("Contact registration differs from observed channels")
                for number in sorted(registered):
                    append(label, "channel_power", number, goal, values[str(number)])
        if len(plan) == start:
            raise ValueError("A requested device group is empty")
    version = {"scene": recipe, "gateway": status["gateway_identity"], "members": plan}
    if any("labels" in step for step in recipe["steps"]):
        # A later name/binding change invalidates the confirmation shown to the employee.
        version["display_bindings"] = {
            m["label"]: [live[m["label"]].get("display_name") or m["label"],
                         snapshot.get("lamp_bindings", {}).get(live[m["label"]].get("display_name"), {}).get("target_handle")]
            for m in plan
        }
    canonical = json.dumps(version, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"revision": hashlib.sha256(canonical).hexdigest(), "members": plan, "observations": observations}
