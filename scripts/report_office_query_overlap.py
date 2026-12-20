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
    from .report_office_turn_latency import _ms, _network_sample, _optimistic_call_budget, _workflow_stats
else:
    from report_office_turn_latency import _ms, _network_sample, _optimistic_call_budget, _workflow_stats


def measure(row):
    dom = row["dom"]
    if (row.get("sent") is not True or any(k in row for k in ("submitted", "send", "ack", "observed"))
            or dom["failed"] is not False or row.get("no_anchor") or row.get("ui_error")
            or dom["visible"] != "visible" or dom["visibleEnd"] != "visible"
            or dom["cleared"] is not True or type(row["inventory"]) is not bool):
        raise ValueError("expected a verified visible query")
    return decision_spans(row)


def decision_spans(row):
    """Shared wall-clock boundaries up to the decision, independent of the resulting action."""
    dom, metrics = row["dom"], row["metrics"]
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
    at_entry = "entry_read_notice_ms" in metrics
    graph = "graph_read_lead_ms" in metrics
    if early != ("early_join_ms" in metrics) or ((has_notice or at_entry or graph) and not early):
        raise ValueError("incomplete early timing")
    # With a completed read the verified stream can publish it before the
    # ledger claim finishes. Require a dedicated offset, never infer it from
    # the page being faster. Two paths cannot publish the same notification.
    notice = _ms(metrics, "entry_read_notice_ms") if at_entry else setup
    if at_entry and (has_notice or notice > setup):
        raise ValueError("inconsistent entry notice")
    if graph:
        notice = -_ms(metrics, "graph_read_lead_ms")
        if has_notice or at_entry or entry + notice < read:
            raise ValueError("inconsistent graph notice")
    if "live_read_lag_ms" in metrics:
        if (not graph or "before_history" not in metrics or _ms(metrics, "before_history") != 1
                or read + _ms(metrics, "live_read_lag_ms") > entry + notice):
            raise ValueError("live notification requires a verified dashboard observation")
    if "live_after_hook" in metrics and (
            "live_read_lag_ms" not in metrics or _ms(metrics, "live_after_hook") != 1):
        raise ValueError("missing live observation after the model hook")
    overlap = _ms(metrics, "early_overlap_ms") if early else 0
    join = _ms(metrics, "early_join_ms") if early else 0
    ahead = _ms(metrics, "advice_overlap_ms") if "advice_overlap_ms" in metrics else 0
    if "advice_overlap_ms" in metrics and (
            not early or ahead > room or has_notice or overlap < max(read, catalog)):
        raise ValueError("unverified early room advice")
    if (not entry + notice <= progress <= end or not first <= inference or first > catalog
            or inference - first > room or overlap + ahead > entry + setup
            or decision + overlap + ahead < max(read, catalog) + room or join > decision
            or room - ahead > decision
            or has_notice and _ms(metrics, "early_read_notice_ms") > join):
        raise ValueError("inconsistent query spans")
    tail = end - entry - setup - decision
    if tail < 0:
        raise ValueError("answer before decision")
    return dict(entry=entry, setup=setup, decision_wait=decision, decision_to_paint=tail,
                inference=inference, catalog_inference=first, room_inference=inference - first,
                overlap=overlap, join=join, read=read, catalog=catalog, room=room, advice_overlap=ahead,
                progress=progress, final=end)


def _stats(values):
    # The catalog request can start before the plugin clock. Compute each
    # call's residual against its own duration, never the remaining wait.
    # This deliberately optimistic estimate erases even overlapping work.
    calls = [dict(catalog_other=r["catalog"] - r["catalog_inference"],
                  room_other=r["room"] - r["room_inference"]) for r in values]
    budget = _optimistic_call_budget([(dict(final=r["final"]), c) for r, c in zip(values, calls, strict=True)])
    return dict(count=len(values), median_ms={k: median(r[k] for r in values) for k in values[0]},
                optimistic_without_call_overhead=budget,
                fastest_ms=min(r["final"] for r in values), slowest_ms=max(r["final"] for r in values),
                under_one_second=sum(r["final"] < 1000 for r in values))


def exposed_call_overhead(row, *, joined):
    """A generous bound on removable model-call time, including SDK and queueing.

    Legacy captures lack a join timestamp. Count their full catalog residual,
    even if some of it ran alongside a device read. An observed zero-length
    join, in contrast, means none of that residual delayed the consumer.
    """
    catalog = row["catalog"] - row["catalog_inference"]
    ahead = row.get("advice_overlap", 0)
    if ahead:
        # The catalog finished before the room call started. Its residual
        # cannot be charged a second time to the consumer. Only the tail of
        # the room call remains exposed, including any overlap with the join.
        return dict(catalog_other=0, room_other=min(row["room"] - ahead, row["room"] - row["room_inference"]))
    if joined:
        if row["join"] + row["room"] > row["decision_wait"] + 1:
            raise ValueError("overlapping join and room request")
        catalog = min(row["join"], catalog)
    return dict(catalog_other=catalog, room_other=row["room"] - row["room_inference"])


def _early_call_budget(values):
    """Remove call overhead only where the consumer can still be waiting.

    Take the actual start of the join and all other work as fixed. Even an
    instant catalog response can save no more than the remaining join. Its
    wait also includes the parallel room read and may include a notice, so
    this remains an optimistic estimate, not a measured network latency.
    A verified early room call can itself overlap the join.
    """
    pairs = [(dict(final=row["final"]), exposed_call_overhead(row, joined=True)) for row in values]
    return _optimistic_call_budget(pairs)


def _service_links(turns):
    """Report sampled service endpoints independently of browser requests.

    Counts are turns, not sockets. Keep unknown classes visible without
    echoing raw keys. An open SSH session is not proof of per-packet routing.
    """
    coverage = dict(sampled=0, unobserved=0, model_link_ssh_all_samples=0,
                    web_non_loopback=0, state_private=0, unexpected=0)
    for _, row in turns:
        if "sample" not in row:
            coverage["unobserved"] += 1
            continue
        sample = row["sample"]
        active = {key for key, count in sample["links"].items() if count}
        coverage["sampled"] += 1
        coverage["model_link_ssh_all_samples"] += sample["links"].get("model_link_ssh") == sample["samples"]
        coverage["state_private"] += "state_private" in active
        remote = {k for k in active if not k.startswith(("web_loop_", "state_loop_", "control_loop_", "model_loop_"))}
        coverage["web_non_loopback"] += any(k.startswith("web_") for k in remote)
        coverage["unexpected"] += bool(remote - {"model_link_ssh", "state_private", "control_private"})
    return coverage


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


def _progress_delivery(row):
    """Use the browser clock, never the arrival time at the test driver.

    Legacy captures label the first custom frame without decoding its stage.
    Keep that distinction in the report. A matching stage, when instrumented,
    is the stronger clock anchor even if another custom frame arrived first.
    """
    edge, dom = row["edge"], row["dom"]
    anchor = "state_read" if "state_read" in edge else "custom"
    frame, text = _ms(edge, anchor), _ms(dom, "progress")
    paint = _ms(dom, "painted")
    if not _ms(edge, "user_turn") <= frame <= text <= paint <= _ms(dom, "finalPaint"):
        raise ValueError("inconsistent browser progress times")
    return dict(frame_to_text=text - frame, text_to_paint=paint - text, frame_to_paint=paint - frame)


def _admission_delivery(row):
    """Match one queue acknowledgement to the outgoing request and thread.

    The browser recorder compares identifiers in memory and exports booleans.
    A local echo or a completed device read cannot substitute for this label.
    """
    frames = row.get("scope")
    if not isinstance(frames, list) or row.get("correlated_id") is not True:
        raise ValueError("missing admission provenance")
    events = [f for f in frames if isinstance(f, list) and f and f[0] == "execution.state"]
    if (len(events) != 1 or len(events[0]) != 5 or not all(v is True for v in events[0][1:])):
        raise ValueError("ambiguous or unmatched queue event")
    edge, dom = row["edge"], row["dom"]
    accepted = _ms(edge, "execution.state")
    text = _ms(dom, "receipt")
    painted = _ms(dom, "receiptPaint")
    if not (_ms(edge, "user_turn") <= accepted <= text <= painted <= _ms(dom, "progress")
            <= _ms(dom, "painted") <= _ms(dom, "finalPaint")):
        raise ValueError("inconsistent admission timing")
    return dict(enter_to_queue_frame=accepted, frame_to_paint=painted - accepted,
                enter_to_receipt=painted, receipt_to_device_progress=dom["painted"] - painted)


def admission_summary(rows):
    visible = [_admission_delivery(r) for r in rows if "receiptPaint" in r["dom"]]
    if not visible:
        return None
    return dict(count=len(visible), unobserved=len(rows) - len(visible),
                below_200_ms=sum(r["enter_to_receipt"] < 200 for r in visible),
                median_ms={k: median(r[k] for r in visible) for k in visible[0]})


def dashboard_pairs(capture, *, compare_advice=False, compare_live=False, compare_context=False,
                    compare_paired=False, reversed_order=False):
    """Require balanced in-browser pairs and proof of which preparation was consumed."""
    context_enabled = compare_context or compare_paired
    if (sum((compare_advice, compare_live, compare_context, compare_paired)) > 1
            or (reversed_order and not (compare_live or context_enabled))):
        raise ValueError("only one feature can vary in a pair")
    result = summarize([capture])
    rows = capture["records"]
    if (capture.get("removed") is not True or len(rows) != 8
            or result["early_turns"] != len(rows) or result["notice_turns"] != len(rows)):
        raise ValueError("expected eight closed local queries with disposable flags")
    observations = []
    hits = 0
    live_lags = []
    contexts = []
    for i, row in enumerate(rows):
        on = i in (1, 2, 5, 6)
        if reversed_order:
            on = not on
        if row["advanced"] is not on or row["inventory"] is not (2 <= i <= 5):
            raise ValueError("expected counterbalanced status and inventory pairs")
        metrics = row["metrics"]
        if compare_paired:
            # Validate the two selected client modes. This alone cannot prove
            # that the model could reuse a result within its one-turn window.
            if row.get("verified_mode") != ("paired-v1" if on else "overlap-v1"):
                raise ValueError("unverified client comparison")
        if compare_advice or compare_live or context_enabled or on:
            if _ms(metrics, "before_history") != 1:
                raise ValueError("preparation not consumed by the graph")
        elif "before_history" in metrics:
            raise ValueError("unexpected preparation in control")
        if "advice_overlap_ms" in metrics:
            if not (compare_paired or ((compare_advice or compare_context) and on)):
                raise ValueError("unexpected extra model overlap")
            if context_enabled:
                cost = _ms(metrics, "score_context_ms")
                hidden = _ms(metrics, "score_context_hidden_ms")
                gap = _ms(metrics, "after_scene_ms")
                if hidden > cost or hidden > _ms(metrics, "early_overlap_ms") or cost - hidden > gap + 1:
                    raise ValueError("inconsistent history overlap")
                contexts.append((cost, hidden, gap))
            hits += 1
        elif any(k in metrics for k in ("score_context_ms", "score_context_hidden_ms", "after_scene_ms")):
            raise ValueError("unconsumed history timing")
        if "live_read_lag_ms" in metrics:
            if not (context_enabled or (compare_live and on)):
                raise ValueError("unexpected live notification")
            live_lags.append(_ms(metrics, "live_read_lag_ms"))
        v = measure(row)
        observations.append(dict(progress=v["progress"], join=v["join"], final=v["final"],
                                 decision=v["entry"] + v["setup"] + v["decision_wait"]))
    pairs = [observations[i:i + 2][::-1 if rows[i]["advanced"] else 1] for i in range(0, 8, 2)]
    stats = {}
    for key in observations[0]:
        base = [a[key] for a, _ in pairs]
        trial = [b[key] for _, b in pairs]
        savings = [x - y for x, y in zip(base, trial, strict=True)]
        stats[key] = dict(reference_ms=median(base), trial_ms=median(trial),
                          median_saved_ms=median(savings), worst_saved_ms=min(savings),
                          faster=sum(s > 0 for s in savings))
    extra = {}
    if context_enabled:
        extra["context_hits"] = len(contexts)
        extra["context_median_ms"] = dict(zip(("total", "hidden", "after_scene"),
                                              [median(column) for column in zip(*contexts)]))
    if compare_paired:
        extra["paired_mode_requests"] = len(pairs)
        extra["context_by_mode"] = {
            mode: sum("advice_overlap_ms" in row["metrics"] for row in rows if row["verified_mode"] == mode)
            for mode in ("overlap-v1", "paired-v1")
        }
    return dict(pairs=len(pairs), advice_hits=hits, live_hits=len(live_lags), **extra,
                live_after_hook=sum("live_after_hook" in row["metrics"] for row in rows),
                live_lag_median_ms=median(live_lags) if live_lags else None, metrics=stats,
                trial_progress_under_200=sum(b["progress"] < 200 for _, b in pairs),
                trial_final_under_1000=sum(b["final"] < 1000 for _, b in pairs))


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
            notices += any(k in row["metrics"] for k in
                           ("early_read_notice_ms", "entry_read_notice_ms", "graph_read_lead_ms"))
    if not turns:
        raise ValueError("empty comparison")
    result = dict(overall=_stats(values), early_turns=early, notice_turns=notices)
    graph = [r for _, r in turns if "graph_read_lead_ms" in r["metrics"]]
    admission = admission_summary([r for _, r in turns])
    if admission is not None:
        result["admission"] = admission
    if graph:
        result["graph_notices"] = dict(
            count=len(graph),
            median_lead_ms=median(r["metrics"]["graph_read_lead_ms"] for r in graph),
            painted_before_entry=sum(r["dom"]["painted"] < r["entry_ms"] for r in graph),
        )
    at_entry = [r for _, r in turns if "entry_read_notice_ms" in r["metrics"]]
    if at_entry:
        result["entry_notices"] = dict(
            count=len(at_entry),
            median_before_setup_complete_ms=median(
                r["metrics"]["before_room_read"] - r["metrics"]["entry_read_notice_ms"] for r in at_entry
            ),
            painted_before_setup_complete=sum(
                r["dom"]["painted"] < r["entry_ms"] + r["metrics"]["before_room_read"] for r in at_entry
            ),
        )
    if early:
        joined = [v for (_, row), v in zip(turns, values, strict=True) if "early_join_ms" in row["metrics"]]
        result["optimistic_without_exposed_call_overhead"] = _early_call_budget(joined)
        # Overlap stops at the earlier of producer completion and consumer
        # arrival. Any idle gap after completion makes this a latest possible
        # start, not the observed start of GPU inference.
        result["early_window"] = dict(
            count=len(joined),
            median_start_upper_bound_ms=median(r["entry"] + r["setup"] - r["overlap"] for r in joined),
            still_waiting_for_input=sum(max(r["read"], r["catalog"]) > r["overlap"] + 1 for r in joined),
            room_call_overlap_observed=sum(r["advice_overlap"] > 0 for r in joined),
        )
    # Separate older captures without in-browser frame times. Make coverage
    # explicit so the subset is never mistaken for the entire comparison.
    deliveries = [_delivery(row, spans) for (_, row), spans in zip(turns, values, strict=True)
                  if "edge" in row]
    if deliveries:
        result["browser_delivery"] = dict(
            count=len(deliveries), unobserved=len(turns) - len(deliveries),
            median_ms={k: median(d[k] for d in deliveries) for k in deliveries[0]})
    for anchor in ("state_read", "custom"):
        rows = [r for _, r in turns if "progress" in r["dom"] and anchor in r.get("edge", {})
                and (anchor == "state_read" or "state_read" not in r["edge"])]
        if rows:
            progress = [_progress_delivery(r) for r in rows]
            result[anchor + "_to_progress"] = dict(
                count=len(rows), unobserved=len(turns) - len(rows),
                median_ms={k: median(d[k] for d in progress) for k in progress[0]})
    for name, inventory in (("inventory", True), ("status", False)):
        subset = [v for (_, r), v in zip(turns, values, strict=True) if r["inventory"] is inventory]
        if subset:
            result[name] = _stats(subset)
    result["network"] = {key: (max if key == "max_gap_ms" else sum)(n[key] for n in networks)
                         for key in networks[0]}
    result["service_link_turns"] = _service_links(turns)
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
