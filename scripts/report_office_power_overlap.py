"""Account for early room scoring on restored, office-local lamp power pairs.

The gateway can accept a command before a fresh state is visible. Keep those
two milestones separate. Inputs stay private and reports contain aggregates.
"""

import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .report_office_query_overlap import _service_links, decision_spans, exposed_call_overhead
    from .report_office_turn_latency import _after_ack, _before_send, _ms, _network_sample
else:
    from report_office_query_overlap import _service_links, decision_spans, exposed_call_overhead
    from report_office_turn_latency import _after_ack, _before_send, _ms, _network_sample


def measure(row):
    dom = row["dom"]
    if (row.get("submitted") is not True or "sent" in row or row.get("state_verified") is not True
            or row.get("receipt_problem") or row.get("no_anchor") or row.get("ui_error")
            or dom["visible"] != "visible" or dom["visibleEnd"] != "visible"
            or dom["cleared"] is not True or dom["failed"] is not False
            or type(row["open"]) is not bool or dom["off"] is not (not row["open"])):
        raise ValueError("expected a verified power change")
    timing = decision_spans(row)
    decision = timing["final"] - timing["decision_to_paint"]
    sent, ack, observed = (_ms(row, k) for k in ("send", "ack", "observed"))
    banner = _ms(dom, "ackPaint")
    if not (decision <= sent <= ack <= banner <= timing["final"] and ack <= observed <= timing["final"]
            and timing["progress"] <= banner):
        raise ValueError("out-of-order power timing")
    parts = dict(to_plugin=timing["entry"], setup=timing["setup"], decision_wait=timing["decision_wait"],
                 decision_to_send=sent - decision, write_rtt=ack - sent, ack_to_readback=observed - ack,
                 readback_to_paint=timing["final"] - observed)
    lead = _before_send(row, parts)
    tail = _after_ack(row)
    # For these field captures the first changed power ends the trace. Check
    # this against the field ledger before interpreting earlier reads as stale.
    # The starting time is intentionally more conservative than receipt time.
    trace = row["trace"]
    last_start = trace[-2][0] - trace[-2][1] if len(trace) > 4 else ack
    bracket = observed - last_start
    # Keep inference, the two pre-write reads, every post-write poll and
    # the observed state lag. Erase even gateway processing inside the ACK.
    # This sensitivity calculation cannot measure wire latency on its own.
    residual = timing["catalog"] + timing["room"] - timing["inference"]
    exposed = exposed_call_overhead(timing, joined="early_join_ms" in row["metrics"])
    removed = sum(exposed.values()) + parts["write_rtt"]
    # Sensitivity only: collapse the entire final observation window, including
    # both reads. This does not date the actual optical transition.
    return dict(**parts, **lead, **tail, first_progress=timing["progress"], inference=timing["inference"],
                calls_excluding_inference=residual, optimistic_saving=removed,
                optimistic_ack=ack - removed, optimistic_final=timing["final"] - removed,
                early_overlap=timing["overlap"], enter_to_send=sent, enter_to_ack=ack,
                ack_to_banner=banner - ack, enter_to_banner=banner, enter_to_readback=observed,
                ack_to_prior_read_start=last_start - ack, observation_window=bracket,
                without_final_window=timing["final"] - bracket, final=timing["final"])


def summarize(captures):
    rows, networks = [], []
    for batch in captures:
        records = batch["records"]
        if (batch["phase"] != "done" or batch["closed"] is not True or batch["restored"] is not True
                or _ms(batch, "hardware_writes") != 2 or not isinstance(records, list) or len(records) != 2
                or records[0]["open"] is not True or records[1]["open"] is not False):
            raise ValueError("expected a restored lamp pair")
        if "traffic" in batch or any("sample" in r for r in records):
            networks.append(_network_sample(batch))
        rows.extend(records)
    if not rows:
        raise ValueError("missing power captures")
    values = [measure(r) for r in rows]
    return dict(
        turns=len(rows),
        turns_with_join=sum("early_join_ms" in r["metrics"] for r in rows),
        optimistic_subsecond_ack=sum(r["optimistic_ack"] < 1000 for r in values),
        optimistic_subsecond_final=sum(r["optimistic_final"] < 1000 for r in values),
        optimistic_fastest_final_ms=min(r["optimistic_final"] for r in values),
        total_ms={k: sum(r[k] for r in values) for k in
                  ("final", "ack_to_readback", "write_rtt", "calls_excluding_inference", "optimistic_saving")},
        median_ms={k: median(r[k] for r in values) for k in values[0]},
        prior_poll_started_after_1s=sum(r["ack_to_prior_read_start"] >= 1000 for r in values),
        prior_poll_started_after_2s=sum(r["ack_to_prior_read_start"] >= 2000 for r in values),
        subsecond_without_final_window=sum(r["without_final_window"] < 1000 for r in values),
        min_ms_without_final_window=min(r["without_final_window"] for r in values),
        network=dict(captures=len(networks), max_gap_ms=max((n["max_gap_ms"] for n in networks), default=None),
                     **{k: sum(n[k] for n in networks) for k in
                        ("browser_http", "browser_ws", "browser_off_host", "samples", "link_local_model_ssh")}),
        services=_service_links([(None, r) for r in rows]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        result = summarize(json.loads(p.read_bytes()) for p in args.captures)
    except (OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete, restored office lamp captures")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
