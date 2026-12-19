"""Summarize office-local read-only Edge timings with optional early scene scoring.

Account for wall time once. The first status read and catalog vote can begin
before plugin entry. Report their durations separately from elapsed segments,
never subtract inferred model time from a partially overlapped wait.
"""

import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .report_office_turn_latency import _ms, _network_sample, _workflow_stats
else:
    from report_office_turn_latency import _ms, _network_sample, _workflow_stats


def measure(row):
    dom, metrics = row["dom"], row["metrics"]
    if (row.get("sent") is not True or any(k in row for k in ("submitted", "send", "ack", "observed"))
            or dom["failed"] is not False or row.get("no_anchor") or row.get("ui_error")
            or dom["visible"] != "visible" or dom["visibleEnd"] != "visible"
            or dom["cleared"] is not True or type(row["inventory"]) is not bool):
        raise ValueError("expected a verified visible query")
    progress = _ms(dom, "painted")
    end = _ms(dom, "finalPaint")
    entry = _ms(row, "entry_ms")
    setup = _ms(metrics, "before_room_read")
    decision = _ms(metrics, "room_read_to_decision_ms")
    inference = _ms(metrics, "room_model_inference_ms")
    first = _ms(metrics, "scene_catalog_inference_ms")
    catalog = _ms(metrics, "scene_catalog")
    read = _ms(metrics, "room_read")
    room = _ms(metrics, "room_model")
    early = "early_overlap_ms" in metrics
    has_notice = "early_read_notice_ms" in metrics
    if early != ("early_join_ms" in metrics) or (has_notice and not early):
        raise ValueError("incomplete early timing")
    overlap = _ms(metrics, "early_overlap_ms") if early else 0
    join = _ms(metrics, "early_join_ms") if early else 0
    if (not entry + setup <= progress <= end or not first <= inference or first > catalog
            or inference - first > room or overlap > entry + setup
            or decision + overlap < max(read, catalog) + room or join > decision
            or has_notice and _ms(metrics, "early_read_notice_ms") > join):
        raise ValueError("inconsistent query spans")
    tail = end - entry - setup - decision
    if tail < 0:
        raise ValueError("answer before decision")
    return dict(entry=entry, setup=setup, decision_wait=decision, decision_to_paint=tail,
                inference=inference, catalog_inference=first, room_inference=inference - first,
                overlap=overlap, join=join, read=read, catalog=catalog, room=room,
                progress=progress, final=end)


def _stats(values):
    return dict(count=len(values), median_ms={k: median(r[k] for r in values) for k in values[0]},
                fastest_ms=min(r["final"] for r in values), slowest_ms=max(r["final"] for r in values),
                under_one_second=sum(r["final"] < 1000 for r in values))


def _delivery(row, spans):
    """One office clock. The browser frame handler precedes DOM and paint.

    The test driver's websocket events ("ws") include observer lag. Never
    substitute those for "edge" or attribute the whole frame wait to the LAN.
    """
    edge, dom = row["edge"], row["dom"]
    sent = _ms(edge, "user_turn")
    decision = spans["final"] - spans["decision_to_paint"]
    finished = spans["entry"] + _ms(row["metrics"], "total_ms")
    frame = _ms(edge, "token")
    answer = _ms(dom, "answer")
    if not sent <= spans["entry"] <= decision <= finished <= frame <= answer <= spans["final"]:
        raise ValueError("inconsistent browser or plugin clock")
    return dict(enter_to_send=sent, send_to_entry=spans["entry"] - sent,
                decision_to_return=finished - decision, return_to_frame=frame - finished,
                frame_to_answer=answer - frame, answer_to_paint=spans["final"] - answer,
                frame_to_paint=spans["final"] - frame)


def summarize(captures, *, workflow=None):
    turns, values, networks, early, notices = [], [], [], 0, 0
    for batch in captures:
        rows = batch["records"]
        if (batch["phase"] != "done" or batch["closed"] is not True or _ms(batch, "hardware_writes")
                or not isinstance(rows, list) or not rows):
            raise ValueError("incomplete or non-query capture")
        networks.append(_network_sample(batch))
        for idx, row in enumerate(rows):
            values.append(measure(row))
            turns.append(("first" if not idx else "subsequent", row))
            early += "early_overlap_ms" in row["metrics"]
            notices += "early_read_notice_ms" in row["metrics"]
    if not turns:
        raise ValueError("empty comparison")
    result = dict(overall=_stats(values), early_turns=early, notice_turns=notices)
    # Separate older captures without in-browser frame times. Make coverage
    # explicit so the subset is never mistaken for the entire comparison.
    deliveries = [_delivery(row, spans) for (_, row), spans in zip(turns, values, strict=True)
                  if "edge" in row]
    if deliveries:
        result["browser_delivery"] = dict(
            count=len(deliveries), unobserved=len(turns) - len(deliveries),
            median_ms={k: median(d[k] for d in deliveries) for k in deliveries[0]})
    for name, inventory in (("inventory", True), ("status", False)):
        subset = [v for (_, r), v in zip(turns, values, strict=True) if r["inventory"] is inventory]
        if subset:
            result[name] = _stats(subset)
    result["network"] = {key: (max if key == "max_gap_ms" else sum)(n[key] for n in networks)
                         for key in networks[0]}
    if workflow is not None:
        result["workflow"] = _workflow_stats(workflow, turns)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--workflow", type=Path)
    args = parser.parse_args()
    try:
        workflow = json.loads(args.workflow.read_bytes()) if args.workflow else None
        if args.workflow and not isinstance(workflow, dict):
            raise ValueError("invalid workflow export")
        report = summarize((json.loads(p.read_bytes()) for p in args.captures), workflow=workflow)
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete read-only office-local browser captures")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
