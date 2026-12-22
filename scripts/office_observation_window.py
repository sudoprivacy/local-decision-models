"""Measure a short, local observation window without serving cached data to a live turn.

The caller owns the employee binding and the authenticated, read-only sampler.
The foreground always takes an independent reading. Return durations and agreement
only, never measurements, room identifiers, wall-clock stamps or credentials.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import monotonic


def _ms(seconds):
    return round(seconds * 1000, 3)


def _compare(cached, foreground, arrival, started, finished):
    """Age from *start* of acquisition, including time spent reading the bridge."""
    row = {"live_ms": _ms(finished - started), "queue_ms": _ms(started - arrival)}
    if cached is None:
        return row
    sent, ready, sample = cached
    if not sent <= ready <= arrival:
        raise ValueError("Overlapping or invalid observation")
    row.update(age_ms=_ms(arrival - sent), ready_ms=_ms(arrival - ready),
               same_devices=sample[0] == foreground[0], same_sensors=sample[1] == foreground[1])
    return row


def measure_window(read, active, phases_ms, *, period_ms=500):
    """Run at most 32 seconds. Serialize reads and never backfill a missed tick.

    Place one simulated employee request every second refresh period. A fresh
    read is the reference even on a would-be cache hit. If a refresh is running
    on arrival, count its delay and never use its result as a pre-existing hit.
    """
    phases = tuple(phases_ms)
    if (type(period_ms) is not int or not 500 <= period_ms <= 2000 or not phases
            or len(phases) * 2 * period_ms > 32000
            or any(type(p) is not int or not 0 <= p < period_ms for p in phases)):
        raise ValueError("Invalid observation window")
    stop, io, guard = Event(), Lock(), Lock()
    last = None
    origin = monotonic()
    period = period_ms / 1000
    until = origin + 2 * len(phases) * period

    def acquire():
        if not active() or monotonic() >= until:
            raise RuntimeError("Observation window closed")
        start = monotonic()
        value = read()
        end = monotonic()
        if not active() or type(value) is not tuple or len(value) != 2 or None in value:
            raise RuntimeError("Invalid or revoked observation")
        return start, end, value

    def refresh():
        nonlocal last
        times = []
        try:
            for tick in range(len(phases) * 2):
                due = origin + tick * period
                if stop.wait(max(0, due - monotonic())):
                    break
                if monotonic() - due >= period or not io.acquire(blocking=False):
                    continue
                try:
                    if stop.is_set():
                        break
                    observation = acquire()
                    with guard:
                        last = observation
                    times.append(_ms(observation[1] - observation[0]))
                finally:
                    io.release()
            return times
        except BaseException:
            stop.set()
            raise

    rows = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(refresh)
        try:
            for i, phase in enumerate(phases):
                due = origin + (2 * i + 1) * period + phase / 1000
                if stop.wait(max(0, due - monotonic())):
                    worker.result()
                    raise RuntimeError("Incomplete observation window")
                with guard:
                    arrival, cached = monotonic(), last
                with io:
                    if stop.is_set():
                        worker.result()
                    sent, finished, value = acquire()
                    row = _compare(cached, value, arrival, sent, finished)
                row["late_ms"] = _ms(arrival - due)
                rows.append(row)
        finally:
            stop.set()
        times = worker.result()
    return {"records": rows, "refresh_ms": times, "period_ms": period_ms}
