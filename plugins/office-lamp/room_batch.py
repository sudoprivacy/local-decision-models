"""Employee review and durable receipts for a model-selected group in one room."""

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path


class LampGroupPending(ValueError):
    """The field service recognized this packet but supplied no individual results."""

    @staticmethod
    def item(message):
        return {"message": message, "status": "pending_reconciliation", "executed": None,
                "field_group_status": "pending_reconciliation"}


class LampGroupBlocked(LampGroupPending):
    """A member's earlier acknowledged mismatch prevented dispatch of this group."""

    def __init__(self, member, name):
        super().__init__("An earlier lamp operation requires review")
        self.member = member
        self.name = name

    def item(self, message):
        return {"message": message, "status": "not_dispatched", "executed": False,
                "field_group_status": "previous_power_unresolved", "blocked_here": message == self.member}


def lamp_reference(row, binding, policy):
    """Pin an additional handle or the local status service's primary hardware identity."""
    if not isinstance(binding, dict) or binding.get("bound") is not True:
        raise ValueError("Unenrolled lamp")
    handle = binding.get("target_handle")
    if isinstance(handle, str) and re.fullmatch("[0-9a-f]{64}", handle):
        return handle
    if handle is not None or row.get("demo_lamp") is not True:
        raise ValueError("Missing additional lamp handle")
    # The original field protocol deliberately omits target_handle for its primary.
    # Bind that role to the installed local reader used by this employee's request.
    base = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels" / "OfficeGateway"
    return primary_lamp_reference(policy, json.loads((base / "status.json").read_bytes()))


def primary_lamp_reference(policy, site):
    cfg = policy["status"]
    if cfg["host"] not in ("localhost", "127.0.0.1"):
        raise ValueError("Primary is not served by a local installation")
    if (any(site[k] != policy[k] for k in ("actor", "thread")) or site["port"] != cfg["port"]
            or site["product_type"] != 3):
        raise ValueError("Primary registration differs from this employee's reader")
    key = cfg["service_key"].encode()
    if not hmac.compare_digest(Path(site["status_key_file"]).read_bytes().strip(), key):
        raise ValueError("Different employee status service")
    if (not isinstance(site["gateway_identity"], str) or not site["gateway_identity"]
            or type(site["room_id"]) is not int or type(site["node_id"]) is not int
            or site["room_id"] < 0 or site["node_id"] <= 0):
        raise ValueError("Incomplete primary registration")
    identity = [site["gateway_identity"], site["room_id"], site["node_id"]]
    data = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()
    return "primary:" + hmac.digest(key, data, "sha256").hex()


LAMP_ACTIONS = ("turn_on", "turn_off", "set_member_power")


def power_goal(plan, label):
    if plan["action"] == "set_member_power":
        return {"on": True, "off": False}[plan["goals"][label]]
    return {"turn_on": True, "turn_off": False}[plan["action"]]


def directly_approved_power(policy, plan):
    """Match every model-selected lamp to the site's standing employee power grant."""
    grant = policy.get("direct_group_power")
    if (not isinstance(grant, dict) or grant.get("actor") != policy["actor"]
            or grant.get("thread") != policy["thread"] or not isinstance(grant.get("lamps"), dict)
            or policy.get("room_batch_control") is not True or policy.get("room_named_lamp_control") is not True
            or plan.get("decision_source") != "room" or plan.get("action") not in LAMP_ACTIONS):
        return False
    handles = plan.get("lamp_handles", {})
    members = plan["members"]
    if not 2 <= len(members) == len(handles) == len(set(handles.values())):
        return False
    for member in members:
        handle = handles.get(member["name"])
        if not isinstance(handle, str) or not re.fullmatch(r"(?:primary:)?[0-9a-f]{64}", handle):
            return False
        if grant["lamps"].get(member["label"]) != handle:
            return False
    return True


def selected_lamps(group, rows):
    match = re.fullmatch(r"选定灯具/([0-9a-f]{24})/([1-9a-f][0-9a-f]{0,3})", group)
    if not match:
        raise ValueError("Invalid selected lamp group")
    inventory = sorted((row["label"], row.get("display_name", row["label"]))
                       for row in rows.values() if row["product_type"] == 3)
    wire = json.dumps(inventory, ensure_ascii=False, separators=(",", ":")).encode()
    bits = int(match[2], 16)
    if (not 2 <= bits.bit_count() < len(inventory) <= 13 or bits >> len(inventory)
            or len({name for _, name in inventory}) != len(inventory)
            or hashlib.sha256(wire).hexdigest()[:24] != match[1]):
        raise ValueError("Selected lamp inventory changed or selection is invalid")
    return {label for i, (label, _) in enumerate(inventory) if bits & (1 << i)}


def members(decision, snapshot, policy):
    """Resolve every selected label or reject the whole group before suggesting it."""
    action = decision["action"]
    lights = action in LAMP_ACTIONS
    if not lights and action not in ("close_contact", "open_contact"):
        raise ValueError("Unknown group operation")
    if policy.get("room_named_lamp_control" if lights else "channel_control") is not True:
        raise ValueError("Group control for this family is not enrolled")
    group = decision["group"]
    if not isinstance(group, str) or not 1 <= len(group) <= 55 or not group.isprintable():
        raise ValueError("Invalid group")
    labels = decision["members"]
    if not isinstance(labels, list) or not 1 <= len(labels) <= 13 or len(set(labels)) != len(labels):
        raise ValueError("No complete group")
    rows = {r["label"]: r for r in snapshot["devices"]}
    if len(rows) != len(snapshot["devices"]):
        raise ValueError("Ambiguous room labels")
    if action == "set_member_power":
        lamps = {label for label, r in rows.items() if r["product_type"] == 3}
        goals = decision.get("goals")
        if (snapshot.get("absolute_lamp_power") is not True or snapshot.get("group_lamp_power") is not True
                or snapshot.get("group_lamp_member_goals") is not True
                or not isinstance(goals, dict) or set(goals) != lamps
                or any(g not in ("on", "off", "keep") for g in goals.values())
                or {label for label, g in goals.items() if g != "keep"} != set(labels)
                or {goals[label] for label in labels} != {"on", "off"}):
            raise ValueError("Incomplete or unsupported per-lamp goals")
        retained_lamp_power(snapshot, set(labels))
    elif "goals" in decision:
        raise ValueError("Unexpected per-lamp goals for a uniform decision")
    kinds = {"全部灯具": 3, "全部开关面板": 13, "全部双路继电器": 7}
    if group in kinds:
        expected = {r["label"] for r in rows.values() if r["product_type"] == kinds[group]}
    elif lights and group.startswith("选定灯具/"):
        expected = selected_lamps(group, rows)
    elif group.startswith("全部") and lights:
        family = group[2:]
        expected = {r["label"] for r in rows.values() if r["product_type"] == 3 and family and
                    re.sub(r"[\s_-]*[0-9]+$", "", r.get("display_name", "")).strip() == family}
    elif group.startswith("保留") and lights:
        excluded = group[2:]
        lamps = [r for r in rows.values() if r["product_type"] == 3]
        if not excluded or sum(r.get("display_name") == excluded for r in lamps) != 1:
            raise ValueError("Excluded lamp is missing or ambiguous")
        expected = {r["label"] for r in lamps if r.get("display_name") != excluded}
    elif group.startswith("灯具保留：") and lights:
        family = group.removeprefix("灯具保留：")
        lamps = {r["label"]: re.sub(r"[\s_-]*[0-9]+$", "", r.get("display_name", "")).strip()
                 for r in rows.values() if r["product_type"] == 3}
        if not family or family not in lamps.values():
            raise ValueError("Preserved lamp family is no longer registered")
        expected = {label for label, name in lamps.items() if name != family}
    else:
        raise ValueError("Unknown device group")
    if set(labels) != expected:
        raise ValueError("Group membership changed")
    result = []
    for label in labels:
        row = rows[label]
        if row["online"] is not True:
            raise ValueError("Member is offline")
        if lights:
            name = row.get("display_name")
            if (row["product_type"] != 3 or not isinstance(name, str) or not name.isprintable()
                    or sum(r.get("display_name") == name for r in rows.values()) != 1
                    or type(row["state"].get("power")) is not bool):
                raise ValueError("Lamp is not uniquely identifiable")
            result.append({"label": label, "name": name})
        else:
            values = row["state"].get("channel_power")
            if row["product_type"] not in (7, 13) or not isinstance(values, dict) or not values:
                raise ValueError("Missing channels")
            for channel in sorted(values):
                if channel not in ("1", "2", "3", "4", "5", "6") or type(values[channel]) is not bool:
                    raise ValueError("Unknown channel state")
                if [label, int(channel)] not in policy.get("room_batch_contacts", []):
                    raise ValueError("Contact is outside the enrolled group scope")
                result.append({"label": label, "channel": channel})
    return result


def retained_lamp_power(snapshot, selected):
    """Compare only the power of lamps outside the reviewed group using the same room read."""
    power = {}
    names = set()
    labels = set()
    bindings = snapshot.get("lamp_bindings", {})
    if not isinstance(bindings, dict):
        raise ValueError("Invalid room lamp bindings")
    for row in snapshot["devices"]:
        if row["product_type"] != 3:
            continue
        label = row["label"]
        name = row.get("display_name") or label
        if label in labels or name in names:
            raise ValueError("Ambiguous room lamp identity")
        labels.add(label)
        names.add(name)
        if label in selected:
            continue
        current = row["state"].get("power")
        if row["online"] is not True or type(current) is not bool:
            raise ValueError("Retained lamp has no current power reading")
        binding = bindings.get(name, {})
        if not isinstance(binding, dict):
            raise ValueError("Invalid retained lamp binding")
        identity = (label, name, row.get("demo_lamp") is True, binding.get("bound"), binding.get("target_handle"))
        power[identity] = current
    return power


def at_goal_count(plan, rows):
    """Count the model-selected members after members() has validated the field types."""
    count = 0
    for member in plan["members"]:
        goal = power_goal(plan, member["label"]) if "name" in member else plan["action"] == "close_contact"
        state = rows[member["label"]]["state"]
        current = state["power"] if "name" in member else state["channel_power"][member["channel"]]
        count += int(current is goal)
    return count


def database():
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "state") / "LocalDecisionModels"
    base.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(base / "office-room-batches.sqlite3", timeout=5)
    try:
        db.row_factory = sqlite3.Row
        # Changing journal mode needs an exclusive lock. A concurrent reader of
        # an old batch may still be using the existing rollback journal.
        if db.execute("PRAGMA journal_mode").fetchone()[0] == "delete":
            try:
                db.execute("PRAGMA journal_mode=WAL").fetchone()
            except sqlite3.OperationalError as error:
                if (error.sqlite_errorcode & 0xff) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
        db.execute("PRAGMA synchronous=FULL")
        with db:
            db.execute("BEGIN")
            db.execute("CREATE TABLE IF NOT EXISTS batches (code TEXT PRIMARY KEY, actor TEXT, thread TEXT, "
                       "source TEXT, created REAL, plan TEXT, state TEXT, UNIQUE(actor,thread,source))")
            db.execute("CREATE TABLE IF NOT EXISTS batch_items (code TEXT, seq INTEGER, data TEXT, PRIMARY KEY(code,seq))")
    except BaseException:
        db.close()
        raise
    return db


def start_confirmed(db, policy, source, plan):
    """Only called after the employee's native confirmation is atomically claimed."""
    code = secrets.token_hex(8)
    with db:
        n = db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?,?) ON CONFLICT(actor,thread,source) DO NOTHING",
                       (code, policy["actor"], policy["thread"], source, time.time(),
                        json.dumps(plan, ensure_ascii=False), "running")).rowcount
    return code if n == 1 else None


def describe(plan):
    targets = plan["members"]
    if plan["action"] == "set_member_power":
        names = [("打开" if power_goal(plan, m["label"]) else "关闭") + m["name"] for m in targets]
        return f"分别开关 · {len(targets)} 项", "、".join(names)
    names = [m["name"] if "name" in m else f'{m["label"]}第{m["channel"]}路' for m in targets]
    verb = {"turn_on": "开灯", "turn_off": "关灯", "close_contact": "闭合触点", "open_contact": "断开触点"}[plan["action"]]
    return f"{verb} · {len(targets)} 项", "、".join(names)


def preview(code, plan):
    """Reproduce the already delivered text of pre-0.8.24 confirmations."""
    heading, names = describe(plan)
    return (f'待确认 · 批量预览 · {heading}：{names}'
            + f'。\n请核对设备后直接回复「确认执行」；也可以发送「确认批量 {code}」。确认前设备保持原状。')


def reviewed_code(db, policy, source, rendered):
    row = db.execute("SELECT code,plan FROM batches WHERE actor=? AND thread=? AND source=?",
                     (policy["actor"], policy["thread"], source)).fetchone()
    if row:
        plan = json.loads(row["plan"])
        if "members" in plan and rendered == preview(row["code"], plan):
            return row["code"]



def child_id(code, ordinal):
    return "group-" + hashlib.sha256(f"{code}/{ordinal}".encode()).hexdigest()


def insert_item(db, code, index, receipt):
    with db:
        db.execute("INSERT INTO batch_items VALUES (?,?,?)",
                   (code, index, json.dumps(receipt, ensure_ascii=False)))


def record(db, code, index, receipt, *, start_next=False):
    with db:
        updated = db.execute("UPDATE batch_items SET data=? WHERE code=? AND seq=?",
                             (json.dumps(receipt, ensure_ascii=False), code, index))
        if updated.rowcount != 1:
            raise sqlite3.IntegrityError("Missing batch item")
        if start_next:
            next_item = {"message": child_id(code, index + 1), "status": "started"}
            inserted = db.execute("INSERT INTO batch_items VALUES (?,?,?) ON CONFLICT(code,seq) DO NOTHING",
                                  (code, index + 1, json.dumps(next_item))).rowcount
    if start_next and not inserted:
        # Preserve the completed receipt even when the next slot was already claimed.
        raise sqlite3.IntegrityError("Next batch item already exists")


def finish(db, code, state):
    with db:
        db.execute("UPDATE batches SET state=? WHERE code=? AND state='running'", (state, code))


def latest_item(db, policy, name, handle, code=None):
    condition = " AND b.code=?" if code else ""
    rows = db.execute("SELECT i.data FROM batch_items i JOIN batches b ON b.code=i.code "
                      "WHERE b.actor=? AND b.thread=?" + condition + " ORDER BY i.rowid DESC",
                      (policy["actor"], policy["thread"], *((code,) if code else ())))
    for (data,) in rows:
        receipt = json.loads(data)
        if receipt.get("lamp_name") == name and receipt.get("target_handle") == handle:
            if receipt.get("status") in ("applied", "restored", "power_observed") and receipt.get("gateway_ack") is True:
                return receipt
    return None

