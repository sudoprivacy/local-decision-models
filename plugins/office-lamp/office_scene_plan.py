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


def clarify_scene_reply(directory):
    """Show the employee-visible choices without inferring any selection or approval."""
    entries = directory["scenes"] if directory else []
    if not entries:
        return "本次没有执行。当前没有可用的已登记场景。"
    names = "、".join(f"「{entry['name']}」" for entry in entries[:5])
    if len(entries) == 1:
        return f"本次没有执行。当前只登记了{names}。如需立即运行整套场景，请单独发送场景名。"
    more = f"等 {len(entries)} 个场景" if len(entries) > 5 else ""
    return f"本次没有执行。可用场景有{names}{more}。如需立即运行，请单独发送一个完整场景名。"


def device_scope_issue(directory, raw, decision):
    """A device-only proposal does not account for a named, registered scene.

    Check the model's completed proposal, never select a scene or infer intent
    from the wording. A real scene has its own revision and member checks.
    """
    from unicodedata import normalize

    if not directory or decision["action"] == "run_scene":
        return None
    if (decision["action"] not in {"turn_on", "turn_off", "review_restore", "open_contact", "close_contact",
                                  "open", "close", "position", "brighten", "dim", "cooler", "warmer",
                                  "backlight_on", "backlight_off"}
            and not {"room_contact", "room_backlight", "room_brightness", "room_kelvin", "curtain_position"}.intersection(decision)):
        return None
    text = normalize("NFKC", raw).casefold()
    for entry in directory["scenes"]:
        name = entry["name"]
        if normalize("NFKC", name).casefold() in text:
            return (f"你提到了「{name}」，但当前方案只包含单独的设备操作。"
                    "请单独说出要运行的场景，或列出要调整的设备和目标状态。本次没有发送指令。")
    return None


# Device classes used in room selection. Expand the inventory for scope checks
# only. A class mention never selects a scene, an action or a group of targets.
_DEVICE_CLASSES = {
    3: ("灯", "照明"),
    6: ("窗帘", "帘子"),
    7: ("继电器", "双路控制器", "触点", "接点", "背光"),
    13: ("开关", "面板", "触点", "接点", "背光"),
}


def scene_scope_issue(title, raw, snapshot):
    """Veto unrepresented device references on a model-nominated fixed scene.

    A fixed plan has no slot for device overrides. Use the room's own labels
    and the same numbered families as group review. A device name within the
    scene title itself is part of that title, not a separate instruction.
    """
    from unicodedata import normalize

    from .room_batch import _catalog_mentions

    if not isinstance(raw, str) or not raw.strip() or not isinstance(title, str) or not title.strip():
        raise ValueError("Missing scene identity or original request")
    text = normalize("NFKC", raw).casefold()
    name = normalize("NFKC", title).casefold()
    names = {alias for row in snapshot["devices"] for alias in (row["label"], row.get("display_name"))
             if isinstance(alias, str) and alias.strip()}
    if not names:
        raise ValueError("No registered device names")
    for row in snapshot["devices"]:
        names.update(_DEVICE_CLASSES.get(row.get("product_type"), ()))
    for part in text.split(name):
        if part.strip() and _catalog_mentions(names, part)[0]:
            return (f"你在「{title}」之外还提到了具体设备。当前只能按原设置运行整套场景，"
                    "这次没有发送指令。请单独说明要调整的设备，或只说场景名来执行原方案。")
    return None


def direct_approval_key(policy, scene_id, revision, description):
    """Pin the site's standing approval to this employee, conversation and published scene."""
    identity = [policy["actor"], policy["thread"], scene_id, revision, description]
    if not all(isinstance(value, str) and value for value in identity):
        raise ValueError("Incomplete direct scene approval")
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def approved_directly(policy, proposal):
    grants = policy.get("direct_scene_approvals")
    if not isinstance(grants, dict):
        return False
    expected = direct_approval_key(policy, proposal["scene_id"], proposal["plan_revision"], proposal["description"])
    return grants.get(proposal["scene_id"]) == expected


def registered_plan(policy, scene_id, snapshot):
    entry, = (r for r in policy["registered_scenes"] if r["id"] == scene_id)
    cfg = policy["status"]
    if (cfg["host"] not in ("localhost", "127.0.0.1") or policy.get("room_advice") is not True
            or policy.get("legacy_field_transport") is True):
        raise ValueError("Expected the native employee status service")
    base = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels" / "OfficeGateway"
    status = json.loads((base / "status.json").read_bytes())
    if (any(status[k] != policy[k] for k in ("actor", "thread")) or cfg["port"] != status["port"]
            or not hmac.compare_digest(Path(status["status_key_file"]).read_bytes().strip(), cfg["service_key"].encode())):
        raise ValueError("Different site registration")
    recipe = {k: entry[k] for k in ("id", "name", "steps")}
    plan = prepare(recipe, status, policy, snapshot)
    if plan["revision"] != entry["revision"]:
        raise ValueError("Scene targets changed after registration")
    return plan


def step_frame(meta, revision, plan, timestamp):
    steps = []
    for member, before in zip(plan["members"], plan["observations"], strict=True):
        if before != member["goal"]:
            steps.append({k: member[k] for k in ("label", "property", "channel", "goal")} | {"before": before})
    goals = [member["label"] + ("=亮" if member["goal"] else "=灭")
             for start, stop in plan.get("named_lamp_steps", ())
             for member in plan["members"][start:stop]]
    if goals:
        meta = {**meta, "description": meta["description"] + "。本场景登记的灯具目标状态：" + "、".join(goals)}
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
    named_lamp_steps = []
    for step in recipe["steps"]:
        if not isinstance(step, dict):
            raise ValueError("Invalid scene step")
        scope = step.get("targets")
        named = scope == "named_lamps"
        if named:
            goals = step.get("goals")
            if (set(step) != {"targets", "goals"} or not isinstance(goals, dict) or not goals
                    or any(label not in live or live[label]["product_type"] != 3 or type(value) is not bool
                           for label, value in goals.items())):
                raise ValueError("Expected registered lamp labels and boolean power goals")
        elif not {"targets", "goal"} <= step.keys() <= {"targets", "goal", "execution"}:
            raise ValueError("Invalid scene step")
        if "execution" in step and (scope != "room_contacts" or step["execution"] != "independent_nodes"):
            raise ValueError("Independent execution is only supported for a group of contact nodes")
        if scope not in ("room_lamps", "named_lamps", "room_curtains", "room_contacts"):
            raise ValueError("Unknown scene target group")
        start = len(plan)
        for label in sorted(goals if named else live):
            goal = goals[label] if named else step["goal"]
            row = live[label]
            kind, state = row["product_type"], row["state"]
            if scope in ("room_lamps", "named_lamps") and kind == 3:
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
        if named:
            named_lamp_steps.append((start, len(plan)))
    version = {"scene": recipe, "gateway": status["gateway_identity"], "members": plan}
    canonical = json.dumps(version, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"revision": hashlib.sha256(canonical).hexdigest(), "members": plan, "observations": observations,
            "named_lamp_steps": named_lamp_steps,
            "independent_contacts": any(s.get("execution") == "independent_nodes" for s in recipe["steps"])}
