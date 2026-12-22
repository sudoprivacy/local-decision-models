"""Compare two full-sync commits with one atomic lamp packet on empty, synthetic ledgers."""

import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch


def _sample(batch, root, i, count, atomic):
    names = [f"fixture-{j}" for j in range(count)]
    policy = {"actor": "fixture", "thread": "synthetic"}
    plan = {"group": "synthetic", "members": [{"label": n, "name": n} for n in names],
            "lamp_handles": {n: str(j) * 64 for j, n in enumerate(names)}, "action": "turn_on"}
    source = f"input-{i}"
    with patch.dict(os.environ, LOCALAPPDATA=str(root)):
        start = time.perf_counter_ns()
        with closing(batch.database()) as db:
            opened = time.perf_counter_ns()
            if atomic:
                code = batch.start_confirmed(db, policy, source, plan, count)
            else:
                code = batch.start_confirmed(db, policy, source, plan)
                with db:
                    db.executemany("INSERT INTO batch_items VALUES (?,?,?)", [
                        (code, j, json.dumps({"message": batch.child_id(code, j), "status": "started"}))
                        for j in range(count)])
            ready = time.perf_counter_ns()
            assert code and not db.in_transaction and db.execute("PRAGMA synchronous").fetchone()[0] == 2
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert batch.start_confirmed(db, policy, source, plan) is None
            with closing(batch.database()) as reader:
                saved = reader.execute("SELECT code,plan,state FROM batches WHERE source=?", (source,)).fetchall()
                assert [tuple(row) for row in saved] == [(code, json.dumps(plan, ensure_ascii=False), "running")]
                rows = reader.execute("SELECT seq,data FROM batch_items WHERE code=? ORDER BY seq", (code,))
                assert [(j, json.loads(raw)) for j, raw in rows] == [
                    (j, {"message": batch.child_id(code, j), "status": "started"}) for j in range(count)]
    return {"open_us": (opened - start) // 1000, "claim_us": (ready - opened) // 1000}


def compare(prior, candidate, parent=None):
    stop = time.monotonic() + 45
    pairs = []
    with tempfile.TemporaryDirectory(prefix="packet-compare-", dir=parent) as scratch:
        root = Path(scratch).resolve()
        for i in range(34):
            pair = {"size": 2 if i % 4 < 2 else 4, "first": "single" if i % 2 else "double"}
            modes = [("double", prior), ("single", candidate)]
            for name, module in reversed(modes) if i % 2 else modes:
                if time.monotonic() >= stop:
                    raise TimeoutError("Isolated journal comparison timed out")
                pair[name] = _sample(module, root / name, i, pair["size"], name == "single")
            if i >= 2:
                pairs.append(pair)
        for name in ("double", "single"):
            db_path = root / name / "LocalDecisionModels" / "office-room-batches.sqlite3"
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
                assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                assert db.execute("SELECT count(*) FROM batches").fetchone() == (34,)
                assert db.execute("SELECT count(*) FROM batch_items").fetchone() == (100,)
    return pairs
