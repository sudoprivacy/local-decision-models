"""A single foreground test run, bound to an employee and thread.

The supervisor owns this private file, verifies the approved test scope and
the authenticated office session separately, and removes the file on exit.
There is deliberately no endpoint for a chat message to create or extend a run.
"""

import sqlite3
import time
from contextlib import closing
from pathlib import Path

CLOSED = "当前没有为此对话开启的实灯试验。未提交设备请求。"
UNKNOWN = "没有取得完整的核验结果。请先核对现场状态，不要重发。"
TABLE = """
CREATE TABLE trial (
    id INTEGER PRIMARY KEY CHECK (id=1),
    ticket TEXT NOT NULL UNIQUE,
    actor TEXT NOT NULL,
    thread TEXT NOT NULL,
    agent TEXT NOT NULL,
    start REAL NOT NULL,
    expires REAL NOT NULL CHECK (expires>start AND expires-start<=120),
    message TEXT,
    text TEXT,
    answer TEXT
)
"""


def forward(path: Path, actor, thread, agent, message, text, *, timeout=115):
    if (
        not path.is_file()
        or path.is_symlink()
        or not all(type(value) is str and value.strip() for value in (actor, thread, message, text))
        or len(text) > 300
        or agent is not None
        and (type(agent) is not str or not agent)
    ):
        return CLOSED
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=2)) as db:
        now = time.time()
        with db:
            ticket = db.execute(
                """UPDATE trial SET message=?,text=? WHERE id=1 AND actor=? AND thread=?
                AND (? IS NULL OR agent=?) AND message IS NULL AND answer IS NULL
                AND start<=? AND expires>? RETURNING ticket""",
                (message, text, actor, thread, agent, agent, now, now),
            ).fetchall()
        if len(ticket) != 1:
            return CLOSED
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            row = db.execute(
                "SELECT answer FROM trial WHERE id=1 AND ticket=? AND message=? AND actor=? AND thread=?",
                (ticket[0][0], message, actor, thread),
            ).fetchone()
            if not row:
                return UNKNOWN
            if row[0] is not None:
                return row[0] if type(row[0]) is str and 0 < len(row[0]) <= 320 else UNKNOWN
            time.sleep(0.10)
    return UNKNOWN
