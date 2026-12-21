"""Opt-in timing for the disposable office receipt fixture only."""

import asyncio
import gc
import math
import sqlite3
import statistics
import time
from contextlib import contextmanager
from unittest.mock import patch

_now = time.perf_counter_ns


def _union(intervals):
    total = 0
    stop = -1
    for left, right in sorted(intervals):
        total += max(0, right - max(stop, left))
        stop = max(stop, right)
    return total


def measure(events, start, end):
    """Clip all spans to the result-to-owner interval, without double-counting."""
    if end <= start:
        raise ValueError("invalid delivery interval")
    parts = {"gc": [], "full_gc": [], "commit": [], "queue": []}
    for event, left, right in events:
        if right < left:
            raise ValueError("reversed span")
        span = max(start, left), min(end, right)
        if span[0] < span[1]:
            parts[event].append(span)
            if event == "full_gc":
                parts["gc"].append(span)
    elapsed = end - start
    cost = {k: _union(v) for k, v in parts.items()}
    union = _union(parts["gc"] + parts["commit"] + parts["queue"])
    return dict(
        total=elapsed / 1e6,
        **{k: v / 1e6 for k, v in cost.items()},
        commits=len(parts["commit"]),
        queued=len(parts["queue"]),
        outside_gc=(elapsed - cost["gc"]) / 1e6,
        other=(elapsed - union) / 1e6,
    )


def summary(rows):
    """Report inclusive spans. Time outside GC is descriptive, not a speedup."""
    if not rows:
        raise ValueError("missing delivery spans")

    def distribution(key):
        samples = sorted(r[key] for r in rows)
        return [round(statistics.median(samples), 3), round(samples[math.ceil(len(rows) * 0.9) - 1], 3)]

    def by_collection(present):
        group = [r for r in rows if bool(r["full_gc"]) == present]
        return {
            "count": len(group),
            "median_ms": {
                k: round(statistics.median(r[k] for r in group), 3)
                for k in ("total", "full_gc", "outside_gc")
            }
            if group
            else None,
        }

    return {
        "count": len(rows),
        "with_full_gc": by_collection(True),
        "without_full_gc": by_collection(False),
        "commits": sum(r["commits"] for r in rows),
        "executor_starts": sum(r["queued"] for r in rows),
        "p50_p90_ms": {k: distribution(k) for k in rows[0] if k not in ("commits", "queued")},
    }


class Recorder:
    def __init__(self):
        self.events = None
        self.gc_start = None

    def collect(self, phase, info):
        if self.events is None:
            return
        if phase == "start":
            self.gc_start = _now()
        elif phase == "stop" and self.gc_start is not None:
            event = "full_gc" if info["generation"] == 2 else "gc"
            self.events.append((event, self.gc_start, _now()))
            self.gc_start = None

    def start(self):
        self.gc_start = None
        self.events = []

    def stop(self):
        events, self.events = self.events, None
        return events


@contextmanager
def instrument():
    """Do not change transaction boundaries, thread counts or the GC policy."""
    recorder = Recorder()
    loop = asyncio.get_running_loop()
    original_job = loop.run_in_executor
    original_connect = sqlite3.connect

    def submit(executor, fn, *args):
        events = recorder.events
        if events is None or executor is not None:
            return original_job(executor, fn, *args)

        def call():
            events.append(("queue", queued, _now()))
            return fn(*args)

        queued = _now()
        return original_job(None, call)

    class TimedConnection(sqlite3.Connection):
        def commit(self):
            events = recorder.events
            if events is None:
                return super().commit()
            begin = _now()
            try:
                return super().commit()
            finally:
                events.append(("commit", begin, _now()))

        def execute(self, sql, *args, **kwargs):
            events = recorder.events
            if events is None or sql.strip().upper() != "COMMIT":
                return super().execute(sql, *args, **kwargs)
            begin = _now()
            try:
                return super().execute(sql, *args, **kwargs)
            finally:
                events.append(("commit", begin, _now()))

    def connect(*args, **kwargs):
        return original_connect(*args, **kwargs, factory=TimedConnection)

    with patch.object(loop, "run_in_executor", submit), patch.object(sqlite3, "connect", connect):
        gc.callbacks.append(recorder.collect)
        try:
            yield recorder
        finally:
            gc.callbacks.remove(recorder.collect)
