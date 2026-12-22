"""Crash recovery of a reviewed group with a skipped lamp and an in-flight write."""
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path


def test_existing_batch_survives_journal_upgrade_and_abrupt_worker_exit(tmp_path):
    base = tmp_path / "LocalDecisionModels"
    base.mkdir()
    filename = base / "office-room-batches.sqlite3"
    with closing(sqlite3.connect(filename)) as db, db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        db.execute("CREATE TABLE batches (code TEXT PRIMARY KEY, actor TEXT, thread TEXT, source TEXT, "
                   "created REAL, plan TEXT, state TEXT, UNIQUE(actor,thread,source))")
        db.execute("CREATE TABLE batch_items (code TEXT, seq INTEGER, data TEXT, PRIMARY KEY(code,seq))")
        db.execute("INSERT INTO batches VALUES ('old','emp','room','original',0,'{}','complete')")
    plugin = Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"
    worker = """
import os,sys
sys.path.insert(0, sys.argv[1])
import room_batch as b
db = b.database()
assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
assert db.execute('PRAGMA synchronous').fetchone()[0] == 2
policy = dict(actor='emp', thread='room')
code = b.start_confirmed(db, policy, 'new', {})
assert code and b.start_confirmed(db, policy, 'new', {}) is None
b.insert_item(db, code, 0, dict(message='a', status='already_at_state', executed=False))
b.insert_item(db, code, 1, dict(message='b', status='started'))
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", worker, str(plugin)], check=True,
                   env={**os.environ, "LOCALAPPDATA": str(tmp_path)}, timeout=20)
    with closing(sqlite3.connect(filename)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("SELECT source,state FROM batches ORDER BY rowid").fetchall() == [
            ("original", "complete"), ("new", "running")]
        receipts = [json.loads(row[0]) for row in db.execute("SELECT data FROM batch_items ORDER BY seq")]
        assert receipts == [{"message": "a", "status": "already_at_state", "executed": False},
                            {"message": "b", "status": "started"}]


def test_completed_result_and_next_intent_survive_exit_and_conflict(tmp_path):
    plugin = Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"
    worker = """
import os,sys,sqlite3,json
sys.path.insert(0, sys.argv[1])
import room_batch as b
db = b.database()
policy = dict(actor='emp', thread='room')
code = b.start_confirmed(db, policy, 'same', {})
b.insert_item(db, code, 0, {'status':'started'})
b.record(db, code, 0, {'status':'power_observed'}, start_next=True)
with b.database() as reader:
    visible = reader.execute("SELECT data FROM batch_items WHERE code=? ORDER BY seq", (code,)).fetchall()
    assert [json.loads(row[0]) for row in visible] == [
        {'status':'power_observed'}, {'status':'started', 'message':b.child_id(code,1)}]
b.insert_item(db, code, 2, {'status':'earlier-claim'})
try:
    b.record(db, code, 1, {'status':'contact_observed'}, start_next=True)
except sqlite3.IntegrityError:
    pass
else:
    raise AssertionError('duplicate intent succeeded')
assert b.start_confirmed(db, policy, 'same', {}) is None
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", worker, str(plugin)], check=True,
                   env={**os.environ, "LOCALAPPDATA": str(tmp_path)}, timeout=20)
    with closing(sqlite3.connect(tmp_path / "LocalDecisionModels" / "office-room-batches.sqlite3")) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        rows = db.execute("SELECT data FROM batch_items ORDER BY seq").fetchall()
        assert [json.loads(raw)["status"] for raw, in rows] == [
            "power_observed", "contact_observed", "earlier-claim"]


def test_concurrent_first_use_claims_each_review_only_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from importlib.util import module_from_spec, spec_from_file_location
    from threading import Barrier

    path = Path(__file__).resolve().parents[1] / "plugins" / "office-lamp" / "room_batch.py"
    spec = spec_from_file_location("group_journal", path)
    batch = module_from_spec(spec)
    spec.loader.exec_module(batch)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    barrier = Barrier(4)

    def claim():
        barrier.wait(timeout=10)
        with closing(batch.database()) as db:
            return batch.start_confirmed(db, {"actor": "emp", "thread": "room"}, "same-message", {})

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(claim) for _ in range(4)]
        assert sum(future.result(timeout=15) is not None for future in results) == 1


def test_atomic_packet_commit_can_be_recovered_after_abrupt_exit(tmp_path):
    plugin = Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"
    worker = """
import json,os,sys,sqlite3
sys.path.insert(0, sys.argv[1])
import room_batch as b
db = b.database()
db.execute("CREATE TRIGGER omit_second BEFORE INSERT ON batch_items WHEN NEW.seq=1 "
           "BEGIN SELECT RAISE(IGNORE); END")
assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
policy = dict(actor='emp',thread='room')
plan = dict(members=['a', 'b'])
try:
    b.start_confirmed(db,policy,'first',plan,2)
except sqlite3.IntegrityError:
    assert not db.in_transaction
else:
    raise AssertionError('missing member accepted')
assert db.execute("SELECT count(*) FROM batches").fetchone()[0] == 0
assert db.execute("SELECT count(*) FROM batch_items").fetchone()[0] == 0
db.execute("DROP TRIGGER omit_second")
trace = []
db.set_trace_callback(trace.append)
code = b.start_confirmed(db,policy,'second',plan,2)
assert code and not db.in_transaction and trace.count('COMMIT') == 1
assert b.start_confirmed(db,policy,'second',plan,2) is None
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", worker, str(plugin)], check=True,
                   env={**os.environ, "LOCALAPPDATA": str(tmp_path)}, timeout=20)
    with closing(sqlite3.connect(tmp_path / "LocalDecisionModels" / "office-room-batches.sqlite3")) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT source,state FROM batches").fetchall() == [("second", "running")]
        rows = db.execute("SELECT seq,data FROM batch_items JOIN batches USING(code) ORDER BY seq").fetchall()
        assert [i for i, _ in rows] == [0, 1]
        assert [json.loads(raw)["status"] for _, raw in rows] == ["started"] * 2
        assert len({json.loads(raw)["message"] for _, raw in rows}) == 2
