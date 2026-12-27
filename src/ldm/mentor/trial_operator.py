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

from .nine_wire import LAMPS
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


def _review_receipts(costs):
    """Two independently reviewed commands. Only their ACKs carry model timings."""
    if type(costs) is not list or len(costs) != 4 or not all(type(item) is dict for item in costs):
        return False
    for ack, final in zip(costs[::2], costs[1::2], strict=True):
        if any(key.startswith("native_") for key in final if isinstance(key, str)):
            return False
        if type(ack.get("native_reused_room")) is not int or ack["native_reused_room"] != 1:
            return False
        for key in ("native_review_ms", "native_dgx_ms", "native_confirmation_ms"):
            if type(ack.get(key)) is not int or not 0 <= ack[key] <= 120000:
                return False
    return True


def verified_native_cycles(events, *, prior_seq: int, targets: tuple[str, ...]) -> bool:
    """Verify one supervised window starting with all lights off, in predeclared order.

    The operator supplies trusted receipts and independent observations, never chat
    output. Each pair must finish and return to baseline before the next begins.
    This is an evidence check only. It cannot grant permission or initiate a retry.
    """
    return _cycles(events, prior_seq, targets, daily=False)


def verified_daily_cycles(events, *, before, after, targets: tuple[str, ...]) -> bool:
    """Check the same pinned review profile before and after normal employee turns.

    The trusted operator checks the profile digest and absence of a trial file
    on both inspections. No credential or device identity leaves the site.
    """
    for sample in (before, after):
        if (
            type(sample) is not dict
            or "error" in sample
            or sample.get("stage") != "inspect"
            or sample.get("mode") != "review"
            or sample.get("match") is not True
            or sample.get("baseline") is not True
            or sample.get("all_off") is not True
            or type(sample.get("online")) is not int
            or sample["online"] != 13
            or type(sample.get("seq")) is not int
        ):
            return False
    return _cycles(events, before["seq"], targets, daily=True) and after["seq"] == events[-2]["result"]["seq"]


def _cycles(events, prior_seq, targets, *, daily):
    if (
        type(prior_seq) is not int
        or prior_seq < 0
        or type(targets) is not tuple
        or not targets
        or not all(type(n) is str and n in LAMPS for n in targets)
        or len(set(targets)) != len(targets)
        or type(events) is not list
        or len(events) != 2 * len(targets) + 2
        or not all(type(e) is dict and "error" not in e for e in events)
    ):
        return False
    baseline = dict.fromkeys(LAMPS, "off")
    for index, name in enumerate(targets):
        packet, witness = events[2 * index : 2 * index + 2]
        cycle = packet.get("result")
        if packet.get("stage") != "cycle" or not verified_cycle(cycle, prior_seq=prior_seq, power=True):
            return False
        matches = cycle.get("raw_matches")
        if (
            cycle.get("lamp") != name
            or type(matches) is not list
            or len(matches) != 2
            or not all(item is True for item in matches)
            or not _review_receipts(cycle.get("costs"))
            or witness.get("verified") is not True
            or witness.get("independent") != baseline
        ):
            return False
        prior_seq = cycle["seq"]
    close, independent = events[-2:]
    summary = close.get("result")
    return (
        close.get("stage") == "report"
        and type(summary) is dict
        and "error" not in summary
        and "logout_issue" not in summary
        and summary.get("stage") == "done"
        and summary.get("restored") is True
        and summary.get("profile_unchanged" if daily else "window_closed") is True
        and ("window_closed" if daily else "profile_unchanged") not in summary
        # The closing event is separate from the per-lamp write receipts.
        and summary.get("records") == []
        and type(summary.get("hardware_writes")) is int
        and summary["hardware_writes"] == 0
        and type(summary.get("seq")) is int
        and summary["seq"] == prior_seq
        and type(summary.get("completed")) is int
        and summary["completed"] == len(targets)
        and independent.get("final") == baseline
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
