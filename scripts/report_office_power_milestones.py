"""Audit direct employee-page milestones, separately from reconstructed poll gaps.

Use a matched same-video observation to date physical transitions. Neither a
gateway ACK nor a status read is an optical measurement. Never reconstruct
a poll start in this report. Legacy captures may round its end and duration
independently. Flag every failure of the strict, separate timing report.
"""

import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .report_office_power_overlap import _power_offsets, _response_targets, _restored_rows, measure
    from .report_office_query_overlap import admission_summary
    from .report_office_turn_latency import _ms
else:
    from report_office_power_overlap import _power_offsets, _response_targets, _restored_rows, measure
    from report_office_query_overlap import admission_summary
    from report_office_turn_latency import _ms


def _check_ends(row, decision, sent, ack, observed):
    trace = row["trace"]
    if not isinstance(trace, list) or len(trace) < 4:
        raise ValueError("missing gateway events")
    ends = []
    for point in trace:
        if (not isinstance(point, list) or len(point) != 2
                or any(type(v) is not int or v < 0 for v in point) or point[1] > point[0]):
            raise ValueError("invalid gateway event")
        ends.append(point[0])
    if (trace[2] != [ack, 0] or ends[-1] != observed or ends != sorted(ends)
            or not decision <= ends[0] <= ends[1] <= sent):
        raise ValueError("unmatched gateway events")


def _send_budget(events, targets):
    """Where must time be saved, even before dealing with device latency?

    Keep the downstream cost paired to each request. A deadline minus that
    cost is an exclusive ceiling, possibly negative. Time left after send
    cannot establish when a lamp actually changed.
    """
    ack = targets["gateway_ack"]["limit_exclusive_ms"]
    light = targets["optical_change"]["limit_exclusive_ms"]
    remaining = [light - item["send"] for item in events if item["send"] < light]
    return dict(
        at_or_past_ack_limit_before_send=sum(item["send"] >= ack for item in events),
        at_or_past_light_limit_before_send=len(events) - len(remaining),
        positive_light_margin_count=len(remaining),
        largest_positive_light_margin_ms=max(remaining, default=None),
        median_decision_to_send_ms=median(item["send"] - item["decision"] for item in events),
        median_decision_limit_exclusive_ms=median(ack - (item["enter_to_ack"] - item["decision"])
                                                  for item in events),
    )


def summarize(captures, *, optical=None):
    rows, _ = _restored_rows(captures)
    events, clocks, detail_failures = [], set(), 0
    for row in rows:
        if "clock" in row:
            key = _ms(row, "clock")
            if not key or key in clocks:
                raise ValueError("duplicate or missing Enter clock")
            clocks.add(key)
        if ("receipt" in row["dom"]) != ("receiptPaint" in row["dom"]):
            raise ValueError("partial server receipt")
        timing, decision, sent, ack, observed, banner = _power_offsets(row)
        _check_ends(row, decision, sent, ack, observed)
        try:
            measure(row)
        except ValueError as exc:
            # Only report direct timestamps from the known legacy rounding
            # case. Never repair the rejected trace or report its poll gaps.
            trace = row["trace"]
            previous = [decision, *(point[0] for point in trace[:-1])]
            overlaps = [(i, prior - (end - duration))
                        for i, ((end, duration), prior) in enumerate(zip(trace, previous, strict=True))
                        if end - duration < prior]
            if str(exc) != "out-of-order power trace" or overlaps != [(3, 1)]:
                raise
            detail_failures += 1
        events.append(dict(first_progress=timing["progress"], enter_to_ack=ack, decision=decision,
                           send=sent, gateway_rtt=ack - sent, ack_paint=banner, readback=observed,
                           after_ack=observed - ack, final=timing["final"]))
    targets = _response_targets(rows, events, optical)
    return dict(scope="direct_milestones_only", detailed_timing_rejections=detail_failures,
                targets=targets, server_receipt=admission_summary(rows), send_budget=_send_budget(events, targets),
                median_ms={k: median(event[k] for event in events) for k in events[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--optical", type=Path)
    args = parser.parse_args()
    try:
        if len({p.resolve() for p in args.captures}) != len(args.captures):
            raise ValueError("duplicate input")
        frames = json.loads(args.optical.read_bytes()) if args.optical else None
        if args.optical and not isinstance(frames, list):
            raise ValueError("invalid video evidence")
        result = summarize((json.loads(p.read_bytes()) for p in args.captures), optical=frames)
    except (OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete, restored office power captures and matched frame observations")
    print(json.dumps(result, indent=2))
