"""Measurement must not change the behavior of foreground operations."""

import asyncio
import gc
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import office_receipt_spans as spans  # noqa: E402


def test_overlapping_commit_queue_and_gc_are_clipped_to_delivery():
    events = [
        ("queue", 0, 7),
        ("queue", 5, 8),
        ("gc", 6, 10),
        ("full_gc", 11, 13),
        ("commit", 9, 12),
        ("commit", 15, 21),
        ("queue", 23, 24),
    ]
    row = spans.measure(events, 4, 19)
    assert row["queued"] == row["commits"] == 2
    assert row["gc"] == 6e-6 and row["full_gc"] == 2e-6
    assert row["commit"] == 7e-6 and row["queue"] == 4e-6
    assert row["other"] == 2e-6 and row["outside_gc"] == 9e-6
    slow = spans.measure([], 3, 8_000_003)
    report = spans.summary([row, slow])
    assert report["with_full_gc"]["count"] == report["without_full_gc"]["count"] == 1
    assert report["p50_p90_ms"]["total"] == [4.0, 8.0]
    assert spans.summary([slow])["with_full_gc"]["median_ms"] is None


def test_bad_spans_are_rejected():
    with pytest.raises(ValueError):
        spans.measure([], 5, 5)
    with pytest.raises(ValueError):
        spans.measure([("gc", 7, 2)], 0, 10)
    with pytest.raises(ValueError):
        spans.summary([])


def test_monitor_restores_loop_gc_and_database_after_exception():
    async def check():
        loop = asyncio.get_running_loop()
        job, connect, callbacks = loop.run_in_executor, sqlite3.connect, list(gc.callbacks)
        threshold = gc.get_threshold()
        with pytest.raises(LookupError), spans.instrument() as record:
            db = sqlite3.connect(":memory:")
            try:
                record.start()
                db.execute("create table sample(value integer unique)")
                db.execute("insert into sample values(1)")
                db.commit()
                db.execute("insert into sample values(2)")
                db.execute("COMMIT")
                with pytest.raises(sqlite3.IntegrityError):
                    db.execute("insert into sample values(1)")
                db.rollback()
                assert await asyncio.to_thread(sum, [1, 2]) == 3
                assert db.execute("select count(*) from sample").fetchone()[0] == 2
                gc.collect(0)
                events = record.stop()
                assert [k for k, _, _ in events].count("commit") == 2
                assert {"queue", "gc"} <= {k for k, _, _ in events}
            finally:
                db.close()
            raise LookupError
        assert loop.run_in_executor == job and sqlite3.connect is connect
        assert gc.callbacks == callbacks and gc.get_threshold() == threshold

    asyncio.run(check())
