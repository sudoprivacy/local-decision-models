"""Bound employee-to-site timing without assuming equal outbound and return latency.

Each sample is (local send, remote stamp, local receive), in Unix milliseconds,
with the remote stamp made while handling that specific request. Use a trusted
echo from the clock that supplies the field events, never an HTTP Date header.
These intervals assume stable clocks between the bursts. They measure the
timestamped event, not the first optically visible change in a lamp.
"""

import math
from dataclasses import dataclass


def _stamp(value):
    if type(value) not in (float, int) or not 1e12 <= value < 1e13:
        raise ValueError("Expected a finite Unix millisecond timestamp")
    return value


def _burst(samples):
    low, high = -math.inf, math.inf
    first = last = previous_site = None
    count = 0
    for sent, site, received in samples:
        _stamp(sent)
        _stamp(site)
        _stamp(received)
        if sent > received or (last is not None and (sent < last or site < previous_site)):
            raise ValueError("Clock went backwards or echo order is uncertain")
        first = sent if first is None else first
        last, previous_site = received, site
        # At the instant the peer sampled its clock, local time had to lie
        # in [sent, received]. Intersect all such constraints in this burst.
        low, high = max(low, site - received), min(high, site - sent)
        count += 1
    if count < 2 or low > high:
        raise ValueError("Insufficient or conflicting clock samples")
    return first, last, low, high


@dataclass(frozen=True)
class Timing:
    earliest_ms: int
    latest_ms: int


def measure(before, after, enter_ms, site_event_ms, *, max_span_ms, resolution_ms=1):
    """Estimate a site's event time relative to the local Enter key, with a conservative rounding allowance."""
    start, end_first, low1, high1 = _burst(before)
    start_last, end, low2, high2 = _burst(after)
    _stamp(enter_ms)
    _stamp(site_event_ms)
    if type(max_span_ms) is not int or max_span_ms < 1 or end - start > max_span_ms:
        raise ValueError("Clock samples are too far apart")
    if type(resolution_ms) is not int or not 1 <= resolution_ms <= 1000:
        raise ValueError("Invalid timestamp resolution")
    low, high = max(low1, low2), min(high1, high2)
    if low > high:
        raise ValueError("Clock offset changed between samples")
    # One unit for each event timestamp and two for the echo timestamps.
    allowance = 4 * resolution_ms
    if not end_first + allowance < enter_ms < start_last - allowance:
        raise ValueError("Submission is not bracketed by the two echo bursts")
    earliest = math.floor(site_event_ms - high - enter_ms - allowance)
    latest = math.ceil(site_event_ms - low - enter_ms + allowance)
    if enter_ms + latest >= start_last or enter_ms + earliest <= end_first:
        raise ValueError("Site event is outside the clock measurement window")
    return Timing(earliest, latest)


def observed_after(before, after, enter_ms, prior_site_ms, final_site_ms, *, max_span_ms, deadline_ms):
    """Accept only if both observations are ordered around Enter for every plausible clock offset."""
    if type(deadline_ms) is not int or deadline_ms < 1:
        raise ValueError("Invalid observation deadline")
    # Allow one-shot iterables, but use exactly the same samples on both sides.
    left, right = tuple(before), tuple(after)
    prior = measure(left, right, enter_ms, prior_site_ms, max_span_ms=max_span_ms)
    final = measure(left, right, enter_ms, final_site_ms, max_span_ms=max_span_ms)
    if prior.latest_ms >= 0 or final.earliest_ms <= 0 or final.latest_ms > deadline_ms:
        raise ValueError("Cannot establish observation order and deadline")
    return final
