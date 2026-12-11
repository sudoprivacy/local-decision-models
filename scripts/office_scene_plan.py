"""Resolve a site-authored scene against the employee's live, registered room."""

import hashlib
import json
import re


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
        if not isinstance(step, dict) or set(step) != {"targets", "goal"}:
            raise ValueError("Invalid scene step")
        scope, goal = step["targets"], step["goal"]
        if scope not in ("room_lamps", "room_curtains", "room_contacts"):
            raise ValueError("Unknown scene target group")
        start = len(plan)
        for label in sorted(live):
            row = live[label]
            kind, state = row["product_type"], row["state"]
            if scope == "room_lamps" and kind == 3:
                name = row.get("display_name")
                grant = snapshot.get("lamp_bindings", {}).get(name) or {}
                handle = grant.get("target_handle")
                primary = row.get("demo_lamp") is True and enrolled[label]["node_id"] == status["node_id"]
                if (type(goal) is not bool or not name or grant.get("bound") is not True
                        or sum(r.get("display_name") == name for r in devices) != 1
                        or (not goal and snapshot.get("absolute_lamp_power") is not True)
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
    canonical = json.dumps(version, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"revision": hashlib.sha256(canonical).hexdigest(), "members": plan, "observations": observations}
