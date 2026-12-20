"""Compare three gateway state sources in one restored local employee trial.

This compares observation times on one host, not the time a bulb lit up.
Only the original field executor is on the control path. The concurrent
reader samples the full room and receives unsolicited property reports.
"""

import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .report_office_power_overlap import summarize as power_summary
    from .report_office_turn_latency import _ms
else:
    from report_office_power_overlap import summarize as power_summary
    from report_office_turn_latency import _ms


def _lux(value):
    return type(value) in (float, int) and 0 <= value <= 65536


def _validate(probe, start, end):
    if (probe["closed"] is not False or probe["complete"] is not True or "timeout" in probe
            or _ms(probe, "unmatched") != 0):
        raise ValueError("incomplete independent observation")
    rows = probe["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("missing room samples")
    last = -1
    for sent, received, on, a, b in rows:
        if (type(sent) is not int or type(received) is not int or not last < sent <= received
                or type(on) is not bool or not _lux(a) or not _lux(b)):
            raise ValueError("invalid room sample")
        last = received
    if (rows[0][1] >= start or rows[-1][0] <= end
            or last - rows[0][0] > _ms(probe, "duration") + 1):
        raise ValueError("listener did not cover the trial")
    for key in ("push", "push_lux"):
        if not isinstance(probe[key], list):
            raise ValueError("invalid property stream")
        prior = rows[0][0]
        for event in probe[key]:
            at = event[0]
            if type(at) is not int or not prior <= at <= last:
                raise ValueError("unanchored property")
            if key == "push":
                if len(event) != 2 or type(event[1]) is not bool:
                    raise ValueError("invalid power report")
            elif len(event) != 3 or type(event[1]) is not int or event[1] not in (0, 1) or not _lux(event[2]):
                raise ValueError("invalid sensor report")
            prior = at


def _compare(row, samples, pushes):
    ack = row["clock"] + row["ack"]
    native = row["observed"] - row["ack"]
    changed = [i for i, sample in enumerate(samples) if sample[2] is row["open"]]
    if (len(changed) < 2 or changed[0] == 0 or changed != list(range(changed[0], len(samples)))
            or samples[changed[0]][0] < ack):
        raise ValueError("expected a single stable post-ACK change")
    first = samples[changed[0]][1] - ack
    stale = [s[0] - ack for s in samples[:changed[0]] if s[0] >= ack]
    notifications = [ts - ack for ts, on in pushes if on is row["open"]]
    push = notifications[0] if notifications else None
    if push is not None and (push < 0 or any(ts >= ack + push and on is not row["open"] for ts, on in pushes)):
        raise ValueError("ambiguous power report")
    return dict(stale_queries=len(stale), last_stale_start_ms=stale[-1] if stale else None,
                first_room_ms=first, field_ms=native, room_lead_ms=native - first,
                first_push_ms=push, push_lead_ms=None if push is None else native - push)


def summarize(capture):
    power = power_summary([capture])
    if (capture["listener_ready"] is not True or _ms(capture, "listener_exit") != 0
            or not power["network"]["captures"] or power["network"]["browser_off_host"]):
        raise ValueError("expected an independent listener and a local browser")
    opening, restoring = capture["records"]
    start, split = (_ms(row, "clock") for row in (opening, restoring))
    if start + opening["dom"]["finalPaint"] >= split:
        raise ValueError("overlapping employee turns")
    probe = capture["collection"]
    _validate(probe, start, split + restoring["dom"]["finalPaint"])
    rows = probe["rows"]
    pushes = probe["push"]
    # A sample straddling the next Enter still belongs to the first turn.
    # No such sample may extend into the next write.
    if any(s[0] < split and s[1] >= split + restoring["send"] for s in rows):
        raise ValueError("room read spans a second write")
    return dict(response_targets=power["response_targets"], samples=len(rows),
                median_query_ms=median(b - a for a, b, *_ in rows),
                sensor_changes=sum(a[3:] != b[3:] for a, b in zip(rows, rows[1:])),
                sensor_reports=len(probe["push_lux"]),
                after_ack_ms={
                    name: _compare(row, [s for s in rows if (s[0] < split) == first],
                                  [p for p in pushes if (p[0] < split) == first])
                    for name, row, first in (("open", opening, True), ("restore", restoring, False))
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    try:
        report = summarize(json.loads(args.capture.read_bytes()))
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        parser.error("invalid or incomplete private capture")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
