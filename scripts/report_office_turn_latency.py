"""Summarize completed office-local Edge query and single-lamp timing captures.

The browser and receipt offsets must share the local Enter-key anchor. The
model timing already includes scene scoring. Room sampling overlaps that
scoring, so neither sample duration nor scene latency is added to the total.
No device access, request text, per-row outputs or input paths in the report.
"""

import argparse
import json
from pathlib import Path
from statistics import median


def _ms(obj, key):
    value = obj[key]
    if type(value) is not int or value < 0:
        raise ValueError("invalid duration")
    return value


def segments(row, *, power):
    dom, metrics = row["dom"], row["metrics"]
    if dom["failed"] is not False or row.get("no_anchor") or row.get("ui_error"):
        raise ValueError("unverified page timing")
    end = _ms(dom, "finalPaint")
    entry = _ms(row, "entry_ms")
    setup = _ms(metrics, "before_room_read")
    decision = _ms(metrics, "room_read_to_decision_ms")
    model = _ms(metrics, "room_model_inference_ms")
    if _ms(metrics, "scene_catalog_inference_ms") > model:
        raise ValueError("inconsistent model timing")
    # Non-overlapping intervals. The residual also includes serialization,
    # model setup and any non-overlapped sampling, not just network time.
    parts = dict(to_plugin=entry, plugin_setup=setup, model=model, decision_residual=decision - model)
    decided = entry + setup + decision
    if power:
        if row.get("submitted") is not True or row.get("state_verified") is not True or "sent" in row:
            raise ValueError("missing independent lamp verification")
        sent, ack, observed = (_ms(row, key) for key in ("send", "ack", "observed"))
        parts.update(decision_to_send=sent - decided, write_rtt=ack - sent,
                     ack_to_observation=observed - ack, observation_to_render=end - observed)
    else:
        if row.get("sent") is not True or any(k in row for k in ("submitted", "send", "ack", "observed")):
            raise ValueError("not a query capture")
        parts["decision_to_render"] = end - decided
    if min(parts.values()) < 0 or sum(parts.values()) != end:
        raise ValueError("overlapping or out-of-order capture")
    return parts


def summarize(captures):
    buckets = {"query": [], "lamp_power": []}
    progress = {key: [] for key in buckets}
    ack_paint = []
    for capture in captures:
        records = capture["records"]
        writes = _ms(capture, "hardware_writes")
        if (capture["phase"] != "done" or capture["closed"] is not True
                or not isinstance(records, list) or not records or writes not in (0, len(records))):
            raise ValueError("incomplete capture")
        if writes and capture["restored"] is not True:
            raise ValueError("missing restoration verification")
        name = "lamp_power" if writes else "query"
        for row in records:
            parts = segments(row, power=bool(writes))
            buckets[name].append(parts)
            dom = row["dom"]
            if dom.get("painted") is not None:
                first = _ms(dom, "painted")
                if not row["entry_ms"] <= first <= dom["finalPaint"]:
                    raise ValueError("out-of-order progress")
                progress[name].append(first)
            if writes and dom.get("ackPaint") is not None:
                displayed = _ms(dom, "ackPaint")
                if not row["ack"] <= displayed <= dom["finalPaint"]:
                    raise ValueError("out-of-order acknowledgement")
                ack_paint.append(displayed)
    result = {}
    for name, rows in buckets.items():
        if not rows:
            continue
        totals = [sum(row.values()) for row in rows]
        summary = {
            "count": len(rows),
            "median_ms": {k: median(row[k] for row in rows) for k in rows[0]},
            "enter_to_render_median_ms": median(totals),
            "render_under_1s": sum(t < 1000 for t in totals),
            "progress_count": len(progress[name]),
            "progress_under_1s": sum(t < 1000 for t in progress[name]),
            "enter_to_progress_median_ms": median(progress[name]) if progress[name] else None,
        }
        if name == "lamp_power":
            acks = [t - row["ack_to_observation"] - row["observation_to_render"]
                    for row, t in zip(rows, totals, strict=True)]
            summary.update(enter_to_ack_median_ms=median(acks), ack_under_1s=sum(t < 1000 for t in acks))
            summary.update(ack_progress_count=len(ack_paint),
                           enter_to_ack_progress_median_ms=median(ack_paint) if ack_paint else None)
        result[name] = summary
    if not result:
        raise ValueError("no captures")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        result = summarize(json.loads(p.read_bytes()) for p in args.captures)
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete same-host office timing captures")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
