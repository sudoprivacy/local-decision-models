"""Project confirmed employee-room power transitions into the residential scorer's context."""

import json
import os
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

from .lamp_review import _database, raw_digest


def open_turn():
    """Own one connection for a single plugin call. Never span I/O with a transaction."""
    path = _database()
    path.parent.mkdir(parents=True, exist_ok=True)
    return closing(sqlite3.connect(path))


def begin(policy, message, text, *, connection=None):
    return _insert(policy, message, text, "pending", connection)


def record_read(policy, message, text):
    """Publish a pure observation atomically, never as an overlapping write.

    The preceding lamp can settle on another worker at any time. Even a
    temporary pending row would invalidate its confirmed undo history.
    """
    return _insert(policy, message, text, "read", None)


def record_scene_read(policy, message, text, prior):
    """Claim only while the verified scene still bounds the undo history."""
    with open_turn() as db, db:
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute("""SELECT message,status FROM room_power_history
            WHERE actor=? AND thread=? AND status NOT IN ('read','booking')
            ORDER BY rowid DESC LIMIT 1""", (policy["actor"], policy["thread"])).fetchone()
        if latest != (prior, "boundary"):
            return "changed"
        return _insert(policy, message, text, "read", db)


def _insert(policy, message, text, status, connection):
    with (nullcontext(connection) if connection is not None else open_turn()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS room_power_history (
            actor TEXT NOT NULL, thread TEXT NOT NULL, message TEXT NOT NULL, digest TEXT NOT NULL,
            status TEXT NOT NULL, binding TEXT, power_before INTEGER, power_after INTEGER,
            UNIQUE(actor,thread,message))""")
        # Install on the normal write path, also for existing databases. The
        # implicit rowid suffix gives newest-first history within one thread.
        db.execute("""CREATE INDEX IF NOT EXISTS room_power_pending
            ON room_power_history(actor,thread,message) WHERE status='pending'""")
        db.execute("""CREATE INDEX IF NOT EXISTS room_power_changes
            ON room_power_history(actor,thread) WHERE status NOT IN ('read','booking')""")
        key = policy["actor"], policy["thread"], message
        digest = raw_digest(text)
        inserted = db.execute("INSERT INTO room_power_history VALUES (?,?,?,?,?,NULL,NULL,NULL) "
                              "ON CONFLICT(actor,thread,message) DO NOTHING", (*key, digest, status)).rowcount
        saved, status = db.execute("SELECT digest,status FROM room_power_history "
                                   "WHERE actor=? AND thread=? AND message=?", key).fetchone()
        if saved != digest:
            raise ValueError("The employee message changed since its first submission")
        return None if inserted else status


def finish(policy, message, event, *, connection=None, expected_status="power"):
    key = policy["actor"], policy["thread"], message
    status, binding, before, after = "boundary", None, None, None
    if event in ("read", "booking"):
        status = event
    elif isinstance(event, (list, tuple)) and len(event) == 4:
        status, binding, before, after = event
        if (status not in ("power", "restored") or not isinstance(binding, str) or not binding
                or type(before) is not bool or type(after) is not bool or before == after):
            raise ValueError("Invalid confirmed field transition")
    with (nullcontext(connection) if connection is not None else open_turn()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if status in ("power", "restored"):
            # Submission order cannot establish physical order for overlapping writes.
            overlap = db.execute("""
                SELECT 1 FROM room_power_history
                WHERE actor=?1 AND thread=?2 AND message<>?3 AND status='pending'
                UNION ALL
                SELECT 1 FROM room_power_history
                WHERE actor=?1 AND thread=?2 AND message<>?3 AND status NOT IN ('read','booking')
                  AND rowid > (SELECT rowid FROM room_power_history WHERE actor=?1 AND thread=?2 AND message=?3)
                LIMIT 1""", key).fetchone()
            if overlap:
                status, binding, before, after = "boundary", None, None, None
        changed = db.execute("""UPDATE room_power_history SET status=?,binding=?,power_before=?,power_after=?
            WHERE actor=? AND thread=? AND message=? AND status='pending'""", (status, binding, before, after, *key))
    return changed.rowcount == 1 and status == expected_status


def observed(policy, message, history_ids, labels, *, connection=None):
    """Expose only state pairs. Private bindings and source messages stay on the web host."""
    events = {}
    seen = set()
    latest = None
    with (nullcontext(connection) if connection is not None else open_turn()) as db:
        rows = db.execute("""SELECT message,status,binding,power_before,power_after FROM room_power_history
            WHERE actor=? AND thread=? AND message<>? AND status NOT IN ('read','booking') ORDER BY rowid DESC""",
                          (policy["actor"], policy["thread"], message))
        any_local_change = False
        for source, status, binding, before, after in rows:
            any_local_change = True
            if status not in ("power", "restored") or binding not in labels or source not in history_ids:
                break
            label = labels[binding]
            if not seen and status == "power":
                latest = label
            if label not in seen and status == "power":
                events[label] = (source, {"label": label, "before": bool(before), "after": bool(after)})
            seen.add(label)
            if len(seen) == len(labels):
                break
        if not any_local_change and history_ids and labels:
            for old in reversed(history_ids):
                saved = db.execute("SELECT status FROM room_power_history WHERE actor=? AND thread=? AND message=?",
                                   (policy["actor"], policy["thread"], old)).fetchone()
                if saved is None:
                    prior = former_open(policy, old, labels)
                    if prior:
                        latest = prior
                        events[prior] = (old, {"label": prior, "before": False, "after": True})
                    break
                if saved[0] not in ("read", "booking"):
                    break
    return events, latest


def former_open(policy, message, labels):
    """Use the installed pre-upgrade field ledger only for a still-outstanding, acknowledged opening."""
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        return None
    root = Path(base) / "LocalDecisionModels" / "OfficeGateway"
    try:
        site = json.loads((root / "turn.json").read_bytes())
        ledger = root / "turns.sqlite"
        if (site["environment"] != "office" or site["grant_mode"] != "repeatable"
                or any(site[k] != policy[k] for k in ("actor", "thread", "port"))
                or Path(site["web_score_key_file"]).resolve() != Path(policy["web_score_key_file"]).resolve()
                or Path(site["ledger"]).resolve() != ledger.resolve()):
            return None
        query = """SELECT m.enrollment,g.binding,t.receipt FROM grant_messages m
            JOIN repeatable_grants g ON g.id=m.enrollment
            JOIN trials t ON t.grant_id=m.cycle AND t.message=m.message
            JOIN prepared p ON p.grant_id=m.cycle
            WHERE m.message=? AND m.kind='open' AND m.refusal IS NULL
            AND NOT EXISTS (SELECT 1 FROM grant_messages newer WHERE newer.enrollment=m.enrollment
                AND newer.rowid>m.rowid AND newer.refusal IS NULL)
            AND NOT EXISTS (SELECT 1 FROM restorations WHERE grant_id=m.cycle)
            AND NOT EXISTS (SELECT 1 FROM verified_recoveries WHERE cycle=m.cycle)
            AND NOT EXISTS (SELECT 1 FROM absolute_closures WHERE trial=p.trial_id)"""
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            matches = db.execute(query, (message,)).fetchall()
        if len(matches) != 1:
            return None
        grant, registered, raw = matches[0]
        receipt = json.loads(raw)
        if (receipt.get("restore_ref") != message or receipt.get("status") != "applied"
                or receipt.get("executed") is not True or receipt.get("gateway_ack") is not True
                or receipt.get("power_before") is not False or receipt.get("power_after") is not True):
            return None
        for identity, label in labels.items():
            primary = identity.startswith("primary:")
            expected = site["grant"] if primary else json.dumps([site["grant"], identity], separators=(",", ":"))
            target = site["target"] if primary else site.get("additional_lamps", {}).get(identity)
            if grant == expected and target and json.loads(registered) == ["office", policy["actor"], policy["thread"], target]:
                if primary:
                    reader = json.loads((root / "status.json").read_bytes())
                    if any(reader[k] != target[k] for k in ("gateway_identity", "room_id", "node_id", "product_type")):
                        return None
                return label
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
        return None
    return None
