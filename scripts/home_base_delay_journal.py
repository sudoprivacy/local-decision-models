"""Durable local plan records for the isolated scheduled-delivery trial.

MossWork owns the clock, execution identity and queue. This private journal
never infers an instruction from a prompt or grants permission to write.
The host authenticates the caller and checks current device approval.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from home_base_delay_delivery import Reservation, _json
from home_base_prepare import private_path

from ldm.mentor.privacy import _unique_object


def _encode(plan):
    if type(plan) is not Reservation:
        raise ValueError("invalid_reservation")
    return _json(dict(asdict(plan), start=plan.start.isoformat()))


def _decode(key, payload, binding):
    try:
        raw = json.loads(payload, object_pairs_hook=_unique_object)
        if not isinstance(raw, dict) or type(raw.get("preserve")) is not list:
            raise ValueError
        raw["preserve"] = tuple(raw["preserve"])
        raw["start"] = datetime.fromisoformat(raw["start"])
        plan = Reservation(**raw)
        if plan.key == key and plan.binding == binding and _encode(plan) == payload:
            return plan
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    raise ValueError("invalid_reservation_record")


def _fence(run):
    return _json([run[k] for k in ("run_id", "node_id", "incarnation", "token")])


class Journal:
    """One file per private installation. Use a new connection per operation."""

    def __init__(self, path: Path):
        self.path = private_path(path.absolute())

    @contextmanager
    def _db(self, *, write=False):
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("missing_reservation_journal")
        uri = self.path.as_uri() + ("?mode=rw" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, timeout=2, uri=True)) as db, db:
            if write:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
            yield db

    def initialize(self):
        # Creation is explicit. A missing journal at recovery is never recreated.
        with self.path.open("xb"):
            pass
        with self._db(write=True) as db:
            db.execute("""CREATE TABLE delay(
                id TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, binding TEXT NOT NULL UNIQUE,
                phase TEXT NOT NULL CHECK(phase IN ('staged','armed','cancelled','attempted','verified','expired')),
                fence TEXT, CHECK((phase IN ('attempted','verified')) = (fence IS NOT NULL))
            )""")

    def stage(self, plan):
        """Write before CronManager.create. Neither side alone enables a dispatch."""
        payload = _encode(plan)
        with self._db(write=True) as db:
            try:
                db.execute("INSERT INTO delay VALUES(?,?,?,'staged',NULL)", (plan.key, payload, plan.binding))
            except sqlite3.IntegrityError:
                raise ValueError("reservation_key_in_use") from None

    @staticmethod
    def _record(db, key):
        row = db.execute("SELECT payload,binding,phase,fence FROM delay WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("unknown_reservation")
        return _decode(key, *row[:2]), row[2], row[3]

    def inspect(self, key):
        """An attempted write has an unknown result until the host confirms readback."""
        with self._db() as db:
            return self._record(db, key)[:2]

    def recover(self, row):
        plan, phase = self.inspect(row.cron_id)
        if phase != "armed":
            raise ValueError("inactive_reservation")
        plan.verify_job(row)
        return plan

    def _at_boot(self, row):
        with self._db(write=True) as db:
            plan, phase, _ = self._record(db, row.cron_id)
            plan.verify_job(row)
            if phase == "armed" and datetime.now(UTC) - datetime.fromisoformat(plan.due) > timedelta(
                seconds=60
            ):
                db.execute("UPDATE delay SET phase='expired' WHERE id=?", (plan.key,))
                return "expired"
            return phase

    async def reconcile(self, manager, keys):
        """Run at exclusive startup, with scheduling paused, for known local jobs only.

        Retire in the journal first. An interrupted cron update can be repeated
        on the next boot. Never supply a different plan or re-enable a row.
        """
        retired = {}
        for key in keys:
            row = manager.get(key)
            if row is None or not row.enabled:
                continue
            if row.cron_id != key:
                raise ValueError("changed_reservation")
            phase = self._at_boot(row)
            if phase == "armed":
                continue
            if row != manager.get(key):
                raise ValueError("changed_reservation")
            await manager.update(key, enabled=0)
            retired[key] = phase
        return retired

    @classmethod
    def _match(cls, db, plan):
        saved, phase, fence = cls._record(db, plan.key)
        if _encode(plan) != _encode(saved):
            raise ValueError("changed_reservation")
        return phase, fence

    def arm(self, plan, row):
        with self._db(write=True) as db:
            if self._match(db, plan)[0] != "staged":
                raise ValueError("inactive_reservation")
            plan.verify_job(row)
            db.execute("UPDATE delay SET phase='armed' WHERE id=?", (plan.key,))

    def cancel(self, plan):
        """Commit before removing the cron row. False means it is too late to promise cancellation."""
        with self._db(write=True) as db:
            phase, _ = self._match(db, plan)
            if phase == "cancelled":
                return True
            if phase not in ("staged", "armed"):
                return False
            db.execute("UPDATE delay SET phase='cancelled' WHERE id=?", (plan.key,))
            return True

    def claim(self, plan, *, run, scheduled, current, request, grace):
        """Serialize cancellation and first attempt. Never reclaim a previous attempt.

        Read the scheduler state and clock after obtaining the lock. Leave
        the transaction before any network I/O. A crash after this commit
        must be reconciled separately even if no device response was stored.
        """
        with self._db(write=True) as db:
            if self._match(db, plan)[0] != "armed":
                return False
            plan.verify(
                run=run,
                scheduled=scheduled(),
                current=current(),
                request=request,
                now=datetime.now(UTC),
                grace=grace,
            )
            db.execute("UPDATE delay SET phase='attempted',fence=? WHERE id=?", (_fence(run), plan.key))
            return True

    def confirm(self, plan, run):
        """Record a readback verified by the caller under the same run fence."""
        with self._db(write=True) as db:
            if self._match(db, plan) != ("attempted", _fence(run)):
                raise ValueError("wrong_reservation_attempt")
            db.execute("UPDATE delay SET phase='verified' WHERE id=?", (plan.key,))
