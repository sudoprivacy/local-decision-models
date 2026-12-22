"""Timestamp one read on the same Windows host as the office observation service.

Use after checking the returned request ID, room and device identities. Never
compare these wall-clock stamps across hosts. Use office_clock_bounds for that.
"""

import sys
import time
from dataclasses import dataclass

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    # Python 3.12 time.time_ns() can lag this source by a Windows timer tick.
    _system_time = ctypes.WinDLL("kernel32", use_last_error=True).GetSystemTimePreciseAsFileTime
    _system_time.argtypes = (ctypes.POINTER(wintypes.FILETIME),)
    _system_time.restype = None

    def _wall_ns():
        stamp = wintypes.FILETIME()
        _system_time(ctypes.byref(stamp))
        ticks = (stamp.dwHighDateTime << 32) | stamp.dwLowDateTime
        return (ticks - 116_444_736_000_000_000) * 100

else:
    _wall_ns = time.time_ns


@dataclass(frozen=True)
class Mark:
    unix_ms: int
    monotonic_ns: int


def mark():
    """Sample UTC to match the site timestamp, and monotonic time for duration."""
    before = time.perf_counter_ns()
    wall = _wall_ns()
    after = time.perf_counter_ns()
    if not 0 <= after - before <= 5_000_000:
        raise ValueError("Uncertain local clock sample")
    return Mark((wall + 500_000) // 1_000_000, (before + after) // 2)


def checked_read_ms(start: Mark, observed_ms: int, end: Mark) -> float:
    """Return monotonic duration only for an observation inside this local request."""
    if any(type(x) is not int or not 10**12 <= x < 10**13
           for x in (start.unix_ms, observed_ms, end.unix_ms)):
        raise ValueError("Expected Unix milliseconds")
    elapsed = end.monotonic_ns - start.monotonic_ns
    wall = end.unix_ms - start.unix_ms
    if elapsed < 0 or wall < 0 or abs(elapsed - wall * 1_000_000) > 5_000_000:
        raise ValueError("Inconsistent local clock interval")
    if not start.unix_ms - 5 <= observed_ms <= end.unix_ms + 5:
        raise ValueError("Observation outside the request interval")
    return elapsed / 1_000_000
