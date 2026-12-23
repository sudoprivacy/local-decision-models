"""Aggregate redacted, ordered observations of one lamp across on/off trials.

The private export's series contains [relative_ack_ms, requested_bit, polls].
Each poll is [reply_ms_from_ack, round_trip_ms]. Export only acknowledged
single-write trials with a verified opposite baseline, stale reads, then
exactly one matching final read. No identifiers or wall clocks are required.
Compatibility with a periodic update is a necessary condition only. These
are bounds for the observed gateway response, not a physical switching time.
"""

import argparse
import json
from pathlib import Path
from statistics import median


def _pair(value):
    if (type(value) is not list or len(value) != 2
            or any(type(x) is not int or x < 0 for x in value)):
        raise ValueError("invalid poll")
    return value


def _window(polls):
    if type(polls) is not list or not polls:
        raise ValueError("missing matching read")
    previous = lower = 0
    for poll in polls:
        end, duration = _pair(poll)
        # Millisecond rounding in the private export can overlap boundaries.
        if end < previous or end - duration < previous - 2:
            raise ValueError("overlapping or out-of-order reads")
        lower, previous = max(0, end - duration), end
    # The final read may already have sampled the new value at its start.
    # Include both entire round trips to avoid inferring an exact change time.
    if len(polls) == 1:
        return 0, previous, None
    stale_end, stale_duration = polls[-2]
    return max(0, stale_end - stale_duration), previous, max(0, lower - stale_end)


def _compatible(first, second, period, jitter):
    """Can the two observed intervals contain distinct ticks of one clock?"""
    minimum = second[0] - first[1] - jitter
    maximum = second[1] - first[0] + jitter
    first_multiple = max(1, -(-minimum // period))
    return first_multiple * period <= maximum


def _summary(windows):
    gaps = [gap for _, _, gap in windows if gap is not None]
    return {
        "trials": len(windows),
        "matched_before_1s": sum(end < 1000 for _, end, _ in windows),
        "stale_read_started_at_or_after_1s": sum(lo >= 1000 for lo, _, _ in windows),
        "median_first_match_ms": median(end for _, end, _ in windows) if windows else None,
        "median_window_ms": median(end - lo for lo, end, _ in windows) if windows else None,
        "with_stale_read": len(gaps),
        "median_between_requests_ms": median(gaps) if gaps else None,
    }


def summarize(series, *, period_ms=2000, jitter_ms=100, max_separation_ms=15000):
    """Compare adjacent eligible opposite requests on the same device only."""
    if (type(series) is not list or not series
            or any(type(v) is not int or v <= 0 for v in (period_ms, max_separation_ms))
            or type(jitter_ms) is not int or jitter_ms < 0):
        raise ValueError("invalid series or thresholds")
    by_goal = [[], []]
    pairs = strict = tolerant = 0
    previous = None
    for item in series:
        if type(item) is not list or len(item) != 3:
            raise ValueError("invalid trial")
        ack, goal, polls = item
        if type(ack) is not int or ack < 0 or type(goal) is not int or goal not in (0, 1):
            raise ValueError("invalid ack or goal")
        lo, hi, gap = _window(polls)
        by_goal[goal].append((lo, hi, gap))
        current = (ack + lo, ack + hi)
        if previous is not None:
            prior_ack, prior_goal, prior_window = previous
            if ack < prior_window[1] or ack <= prior_ack:
                raise ValueError("overlapping or out-of-order trials")
            if goal != prior_goal and ack - prior_ack < max_separation_ms:
                pairs += 1
                strict += _compatible(prior_window, current, period_ms, 0)
                tolerant += _compatible(prior_window, current, period_ms, jitter_ms)
        previous = ack, goal, current
    return {
        "all": _summary(by_goal[0] + by_goal[1]),
        "on": _summary(by_goal[1]),
        "off": _summary(by_goal[0]),
        "adjacent_opposite": {
            "ack_separation_below_ms": max_separation_ms, "pairs": pairs,
            "period_ms": period_ms, "compatible": strict,
            "delta_tolerance_ms": jitter_ms, "compatible_with_tolerance": tolerant,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    try:
        series = json.loads(args.export.read_bytes())["series"]
        result = summarize(series)
    except (OSError, KeyError, ValueError, TypeError):
        parser.error("invalid or unavailable single-lamp timing export")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
