"""Bind a native MossWork confirmation to one employee, message and frozen proposal."""

import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing, nullcontext
from pathlib import Path

from langgraph.config import get_config
from langgraph.types import interrupt


def _database():
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "state")
    return base / "LocalDecisionModels" / "office-lamp-reviews.sqlite3"


def lookup(policy, message, *, offer=None, connection=None, repeat=None):
    path = _database()
    if connection is None:
        if offer is None and not path.exists():
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
    key = policy["actor"], policy["thread"], message
    lease = nullcontext(connection) if connection is not None else closing(sqlite3.connect(path, timeout=5))
    with lease as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS reviews (actor TEXT, thread TEXT, message TEXT, "
                   "offer TEXT NOT NULL, created REAL NOT NULL, status TEXT NOT NULL, PRIMARY KEY(actor,thread,message))")
        if repeat is not None:
            # Only a new turn can spend a standing approval. Never upgrade an old
            # pending card, or let a replay race the original claimant.
            if (message != repeat.message or not interactive() or set(offer) != {"batch", "raw_digest"}
                    or offer["raw_digest"] != raw_digest(offer["batch"]["text"])):
                return None
            stored = json.dumps({**offer, "repeat_approval": repeat.approval}, ensure_ascii=False)
            if db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,'claimed') ON CONFLICT DO NOTHING",
                          (*key, stored, time.time())).rowcount != 1:
                return None
        elif offer is not None:
            db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,'pending') ON CONFLICT DO NOTHING",
                       (*key, json.dumps(offer, ensure_ascii=False), time.time()))
        cursor = db.execute("SELECT offer,created,status FROM reviews WHERE actor=? AND thread=? AND message=?", key)
        cursor.row_factory = sqlite3.Row
        return cursor.fetchone()


def interactive():
    try:
        config = get_config()
    except RuntimeError:
        return False
    return bool(config.get("configurable", {}).get("__pregel_checkpointer"))


def raw_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def claim_direct_scene(policy, message, proposal, text, connection):
    """Commit a new, already approved offer once, before starting a batch.

    The registered room route already owns a pending history row and has
    checked for an existing review. Recheck both in the insert. An existing
    card, even one for an identical proposal, must never be promoted here.
    """
    from .office_scene_plan import approved_directly

    if connection.in_transaction or not interactive() or not approved_directly(policy, proposal):
        return False
    digest = raw_digest(text)
    offer = json.dumps({"scene": proposal, "raw_digest": digest, "direct_scene": True}, ensure_ascii=False)
    created = time.time()
    with connection:
        inserted = connection.execute(
            "INSERT INTO reviews (actor,thread,message,offer,created,status) "
            "SELECT actor,thread,message,?,?,'claimed' FROM room_power_history "
            "WHERE actor=? AND thread=? AND message=? AND digest=? AND status='pending' "
            "ON CONFLICT(actor,thread,message) DO NOTHING",
            (offer, created, policy["actor"], policy["thread"], message, digest),
        ).rowcount
        if inserted != 1:
            return False
        if not 0 <= time.time() - created <= 300:
            raise ValueError("Expired direct scene claim")
    return True


def decide(policy, message, saved, text):
    """A graph resume always reviews the original offer, even if the room has since changed."""
    offer = json.loads(saved["offer"])
    group = offer.get("batch")
    scene = offer.get("scene")
    kind = "场景" if scene else ("批量" if group else "单灯")
    if saved["status"] != "pending" or offer["raw_digest"] != raw_digest(text):
        return False, f"这份{kind}确认已处理或与本条消息不符。请查设备状态和现场回执。"
    if not 0 <= time.time() - saved["created"] <= 300:
        return False, f"这份{kind}确认已过期，请重新说明要操作的设备。"
    if not interactive():
        return False, f"请回到员工对话核对这份{kind}操作。"
    if scene and offer.get("direct_scene") is True:
        from .office_scene_plan import approved_directly
        if not approved_directly(policy, scene):
            return False, "这份场景的直接执行登记已变更，请重新发出请求。"
        approved = True
    else:
        approved = ask_for_confirmation(offer, kind, scene, group)
    now = time.time()
    with closing(sqlite3.connect(_database(), timeout=5)) as db, db:
        n = db.execute("UPDATE reviews SET status=? WHERE actor=? AND thread=? AND message=? "
                       "AND status='pending' AND offer=? AND created BETWEEN ? AND ?",
                       ("claimed" if approved else "cancelled", policy["actor"], policy["thread"],
                        message, saved["offer"], now-300, now)).rowcount
    if n != 1:
        return False, f"这份{kind}确认已过期或已经处理。"
    return approved, "" if approved else f"已取消{kind}操作。"



def ask_for_confirmation(offer, kind, scene, group):
    if scene:
        prompt = f"运行「{scene['name']}」？{scene['description']}。涉及{scene['display']}。"
        selected = f"运行「{scene['name']}」"
    elif group:
        from .room_batch import describe
        heading, names = describe(group)
        prompt = f"{heading}：{names}。是否执行？"
        selected = f"确认{heading}"
    else:
        verb = "打开" if offer["action"] == "turn_on" else "关闭"
        selected = f"只{verb}「{offer['name']}」"
        prompt = "是否执行这项操作？"
    question = {"header": f"本次{kind}操作", "question": prompt,
                "options": [{"label": selected, "description": "执行后核对网关回执。"},
                            {"label": "取消", "description": "保持设备状态。"}]}
    # MossWork always requires a user response for this native question, even in allow-all sessions.
    reply = interrupt({
        "action_requests": [{"name": "ask_user_question", "args": {"questions": [question]}}],
        "review_configs": [{"action_name": "ask_user_question", "allowed_decisions": ["respond", "reject"]}],
    })
    decisions = reply.get("decisions") if isinstance(reply, dict) else None
    return decisions == [{"type": "respond", "message": f"{question['header']}: {selected}"}]
