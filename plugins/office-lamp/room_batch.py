"""Employee review and durable receipts for a model-selected group in one room."""

import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path


def members(decision, snapshot, policy):
    """Resolve every selected label or reject the whole group before suggesting it."""
    action = decision["action"]
    lights = action in ("turn_on", "turn_off")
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
    kinds = {"全部灯具": 3, "全部开关面板": 13, "全部双路继电器": 7}
    if group in kinds:
        expected = {r["label"] for r in rows.values() if r["product_type"] == kinds[group]}
    elif group.startswith("全部") and lights:
        family = group[2:]
        expected = {r["label"] for r in rows.values() if r["product_type"] == 3 and family and
                    re.sub(r"[\s_-]*[0-9]+$", "", r.get("display_name", "")).strip() == family}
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


def database():
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "state") / "LocalDecisionModels"
    base.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(base / "office-room-batches.sqlite3", timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS batches (code TEXT PRIMARY KEY, actor TEXT, thread TEXT, "
               "source TEXT, created REAL, plan TEXT, state TEXT, UNIQUE(actor,thread,source))")
    db.execute("CREATE TABLE IF NOT EXISTS batch_items (code TEXT, seq INTEGER, data TEXT, PRIMARY KEY(code,seq))")
    db.execute("CREATE TABLE IF NOT EXISTS batch_confirmations (code TEXT PRIMARY KEY, actor TEXT, "
               "thread TEXT, message TEXT, UNIQUE(actor,thread,message))")
    return db


def all_at_goal(action, targets, snapshot):
    rows = {row["label"]: row for row in snapshot["devices"]}
    goal = action in ("turn_on", "close_contact")
    for member in targets:
        row = rows[member["label"]]
        state = row["state"]
        if "name" in member:
            binding = snapshot.get("lamp_bindings", {}).get(member["name"], {})
            # The primary lamp is identified by its unique room marker. Only
            # additional lamps receive a target handle from the field service.
            if binding.get("bound") is not True:
                return False
            if not binding.get("target_handle") and not (
                row.get("demo_lamp") is True and sum(r.get("demo_lamp") is True for r in rows.values()) == 1
            ):
                return False
            value = state["power"]
        else:
            value = state["channel_power"][member["channel"]]
        if value is not goal:
            return False
    return bool(targets)


def propose(db, policy, message, text, decision, targets, *, satisfied_at=None):
    plan = {"text": text, "action": decision["action"], "group": decision["group"], "members": targets}
    initial = {**plan, "satisfied_at": satisfied_at} if satisfied_at else plan
    with db:
        db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?,?) ON CONFLICT(actor,thread,source) DO NOTHING",
                   (secrets.token_hex(8), policy["actor"], policy["thread"], message, time.time(),
                    json.dumps(initial, ensure_ascii=False), "observed" if satisfied_at else "pending"))
        row = db.execute("SELECT * FROM batches WHERE actor=? AND thread=? AND source=?",
                         (policy["actor"], policy["thread"], message)).fetchone()
    saved = json.loads(row["plan"])
    sampled = saved.pop("satisfied_at", None)
    if row["state"] == "observed" and sampled and saved == plan:
        state = {"turn_on": "开启", "turn_off": "关闭", "close_contact": "闭合", "open_contact": "断开"}[plan["action"]]
        names = "、".join(member_names(targets))
        return f"{names}共 {len(targets)} 项，网关读回均已{state}。本次无需发送控制指令。\n网关读取时间 {sampled}。"
    if row["state"] != "pending" or saved != plan or time.time() - row["created"] > 300:
        return "这份批量预览已结束，请重新说明要操作的设备。"
    return preview(row["code"], plan)


def member_names(targets):
    return [m["name"] if "name" in m else f'{m["label"]}第{m["channel"]}路' for m in targets]


def preview(code, plan):
    targets = plan["members"]
    names = member_names(targets)
    verb = {"turn_on": "开灯", "turn_off": "关灯", "close_contact": "闭合触点", "open_contact": "断开触点"}[plan["action"]]
    return (f'待确认 · 批量预览 · {verb} · {len(targets)} 项：' + "、".join(names)
            + f'。\n核对后可直接回复，也可在稍后的回复中附上确认码 {code}。')


def reviewed_code(db, policy, source, rendered):
    row = db.execute("SELECT code,plan FROM batches WHERE actor=? AND thread=? AND source=?",
                     (policy["actor"], policy["thread"], source)).fetchone()
    if row and isinstance(rendered, str):
        code = row["code"]
        current = preview(code, json.loads(row["plan"]))
        # Previously displayed proposals can still be present in a reopened chat.
        legacy = current.split("\n", 1)[0] + f"\n请核对设备后直接回复「确认执行」；也可以发送「确认批量 {code}」。确认前设备保持原状。"
        if rendered in (current, legacy):
            return code


def review_context(db, policy, code):
    now = time.time()
    row = db.execute("SELECT plan FROM batches WHERE actor=? AND thread=? AND code=? AND state='pending' "
                     "AND created BETWEEN ? AND ?", (policy["actor"], policy["thread"], code, now - 300, now)).fetchone()
    if row is not None:
        plan = json.loads(row["plan"])
        return {"group": plan["group"], "action": plan["action"], "member_count": len(plan["members"])}


def cancel(db, policy, code):
    with db:
        return db.execute("UPDATE batches SET state='cancelled' WHERE actor=? AND thread=? AND code=? "
                          "AND state='pending'", (policy["actor"], policy["thread"], code)).rowcount == 1



def confirmed_code(db, policy, message):
    row = db.execute("SELECT code FROM batch_confirmations WHERE actor=? AND thread=? AND message=?",
                     (policy["actor"], policy["thread"], message)).fetchone()
    return row["code"] if row else None


def claim(db, policy, code, message):
    with db:
        updated = db.execute("UPDATE batches SET state='running' WHERE code=? AND actor=? AND thread=? "
                             "AND state='pending' AND created BETWEEN ? AND ?",
                             (code, policy["actor"], policy["thread"], time.time() - 300, time.time())).rowcount
        if updated != 1:
            return None
        try:
            db.execute("INSERT INTO batch_confirmations VALUES (?,?,?,?)",
                       (code, policy["actor"], policy["thread"], message))
        except sqlite3.IntegrityError:
            db.rollback()
            return None
        return json.loads(db.execute("SELECT plan FROM batches WHERE code=?", (code,)).fetchone()[0])


def child_id(code, ordinal):
    return "group-" + hashlib.sha256(f"{code}/{ordinal}".encode()).hexdigest()


def start_item(db, code, index, message):
    with db:
        db.execute("INSERT INTO batch_items VALUES (?,?,?)",
                   (code, index, json.dumps({"status": "started", "message": message})))


def record(db, code, index, receipt):
    with db:
        db.execute("UPDATE batch_items SET data=? WHERE code=? AND seq=?",
                   (json.dumps(receipt, ensure_ascii=False), code, index))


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
            if receipt.get("status") in ("applied", "restored") and receipt.get("gateway_ack") is True:
                return receipt
    return None

