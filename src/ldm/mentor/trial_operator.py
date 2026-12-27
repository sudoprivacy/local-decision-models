"""Operator side of a one-turn MossWork acceptance run. No network access."""

from __future__ import annotations

import math
import os
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from .power_trial import FreeInput, PowerScope, PowerTrial, ReviewedGoal


@dataclass(frozen=True, repr=False)
class Employee:
    actor: str
    thread: str
    agent: str


def _verified_step(row, power):
    if type(row) is not dict or row.get("goal") is not power:
        return False
    if any(
        row.get(k) is not True
        for k in ("submitted", "owned_ack", "owned_final", "visible", "ack", "only_target")
    ) or any(k in row for k in ("error", "trace_error", "ui_check_error", "direct_receipt")):
        return False
    counts = {"message_count": 3, "attempts": 1, "independent_reads": 2}
    if any(type(row.get(k)) is not int or row[k] != n for k, n in counts.items()):
        return False
    reads = row.get("read_ms")
    if type(reads) is not list or len(reads) != 2:
        return False
    times = [row.get(k) for k in ("ack_ms", "observed_ms", "ui_ms")] + reads
    if any(type(t) not in (int, float) or not 0 <= t < math.inf for t in times):
        return False
    return times[0] <= times[1] <= times[2]


def verified_cycle(report, *, prior_seq: int, power: bool) -> bool:
    """Check evidence from the authenticated, single-target office runner.

    The runner verifies the device, employee, message IDs and gateway ledger
    locally. Only aggregate evidence from that connection is meaningful here.
    Never accept a model's report or use a failure as permission to retry.
    """
    if (
        type(report) is not dict
        or report.get("stage") != "done"
        or "error" in report
        or report.get("single_owner") is not True
        or report.get("restored") is not True
        or type(report.get("hardware_writes")) is not int
        or report["hardware_writes"] != 2
        or type(power) is not bool
        or type(prior_seq) is not int
        or prior_seq < 0
        or type(report.get("seq")) is not int
        or report["seq"] != prior_seq + 6
    ):
        return False
    rows = report.get("records")
    return (
        type(rows) is list
        and len(rows) == 2
        and _verified_step(rows[0], power)
        and _verified_step(rows[1], not power)
    )


class Invitation:
    def __init__(self, db, ticket, employee, expires):
        self._db = db
        self._ticket = ticket
        self._employee = employee
        self._expires = expires
        self._message = None

    def claim(self, approved: ReviewedGoal | PowerScope) -> PowerTrial | None:
        if type(approved) not in (PowerScope, ReviewedGoal):
            raise ValueError("invalid_scope")
        if self._message is not None:
            raise ValueError("already_claimed")
        actor = self._employee
        row = self._db.execute(
            """SELECT message,text FROM trial WHERE id=1 AND ticket=? AND actor=? AND thread=? AND agent=?
            AND start<=? AND expires=? AND expires>? AND answer IS NULL""",
            (self._ticket, actor.actor, actor.thread, actor.agent, time.time(), self._expires, time.time()),
        ).fetchone()
        if row is None:
            raise ValueError("invalid_invitation")
        message, text = row
        if message is None:
            return None
        self._message = message
        # The original fixture mode stays exact. A site-supplied scope has no
        # reference utterance and requires a second local judgment of the raw text.
        if (
            type(message) is not str
            or not message
            or (type(approved) is ReviewedGoal and text != approved.utterance)
        ):
            self.finish("这次输入与预先核准的试验不同。未提交设备请求。")
            raise ValueError("unreviewed_input")

        def still_current():
            person = self._employee
            current = self._db.execute(
                """SELECT 1 FROM trial WHERE id=1 AND message=? AND text=? AND ticket=?
                AND actor=? AND thread=? AND agent=? AND answer IS NULL
                AND expires=? AND start<=? AND expires>?""",
                (
                    message,
                    text,
                    self._ticket,
                    person.actor,
                    person.thread,
                    person.agent,
                    self._expires,
                    time.time(),
                    time.time(),
                ),
            ).fetchone()
            if not current:
                raise ValueError("invalid_invitation")

        turn = (
            FreeInput(text, approved) if type(approved) is PowerScope else replace(approved, utterance=text)
        )
        return PowerTrial(turn, check_invitation=still_current)

    def finish(self, answer):
        if not self._message or type(answer) is not str or not 0 < len(answer) <= 320:
            raise ValueError("invalid_answer")
        with self._db:
            updated = self._db.execute(
                """UPDATE trial SET answer=? WHERE id=1 AND message=? AND ticket=? AND answer IS NULL""",
                (answer, self._message, self._ticket),
            )
            if updated.rowcount != 1:
                raise ValueError("invalid_ticket")


@contextmanager
def invitation(path: Path, schema: str, employee: Employee, *, ttl=60):
    """Create an exclusive foreground slot. A crash never rearms an old slot."""
    if (
        type(ttl) is not int
        or not 0 < ttl <= 120
        or not all(type(x) is str and x.strip() for x in (employee.actor, employee.thread, employee.agent))
    ):
        raise ValueError("invalid_scope")
    with path.open("xb") as f:
        owned = os.fstat(f.fileno())
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=2)) as db:
            ticket = secrets.token_hex(24)
            start = time.time()
            with db:
                db.execute(schema)
                db.execute(
                    "INSERT INTO trial (id,ticket,actor,thread,agent,start,expires) VALUES (1,?,?,?,?,?,?)",
                    (ticket, employee.actor, employee.thread, employee.agent, start, start + ttl),
                )
            try:
                yield Invitation(db, ticket, employee, start + ttl)
            finally:
                with db:
                    db.execute("DELETE FROM trial WHERE ticket=?", (ticket,))
    finally:
        if path.is_file() and not path.is_symlink() and os.path.samestat(owned, path.stat()):
            path.unlink()
