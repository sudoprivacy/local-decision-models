"""Account for early room scoring on restored, office-local lamp power pairs.

The gateway can accept a command before a fresh state is visible. Keep those
two milestones separate. Inputs stay private and reports contain aggregates.
"""

import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .report_office_query_overlap import (
        _service_links,
        admission_summary,
        decision_spans,
        exposed_call_overhead,
    )
    from .report_office_turn_latency import _after_ack, _before_send, _ms, _network_sample
else:
    from report_office_query_overlap import (
        _service_links,
        admission_summary,
        decision_spans,
        exposed_call_overhead,
    )
    from report_office_turn_latency import _after_ack, _before_send, _ms, _network_sample


def _power_offsets(row):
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
    return timing, decision, sent, ack, observed, banner


def measure(row):
    timing, decision, sent, ack, observed, banner = _power_offsets(row)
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


def _decision_split(values):
    """Measure the remaining wait once the plugin has the model's answer.

    Take differences per turn. Inference can overlap earlier work and the
    median of two timestamps need not describe the same request.
    """
    before, after, accepted = [], [], []
    for v in values:
        decision = v["enter_to_send"] - v["decision_to_send"]
        before.append(decision)
        after.append(v["final"] - decision)
        accepted.append(v["enter_to_ack"] - decision)
    return dict(enter_to_decision_median_ms=median(before),
                decision_to_ack_median_ms=median(accepted),
                decision_to_final_median_ms=median(after),
                decision_to_final_fastest_ms=min(after),
                decision_to_final_subsecond=sum(t < 1000 for t in after))


def _wait_sensitivity(values):
    """Replay zero-duration waits, one turn at a time, with other costs fixed.

    Only remove the decision wait on the critical path. Earlier work can
    overlap inference. Keep both pre-write reads, the command RTT and paint.
    These estimates do not relax the verification needed for actual success.
    """
    def stats(times):
        return dict(fastest_ms=min(times), median_ms=median(times),
                    subsecond=sum(t < 1000 for t in times))

    return dict(
        ack_without_decision_wait=stats([v["enter_to_ack"] - v["decision_wait"] for v in values]),
        final_without_decision_wait=stats([v["final"] - v["decision_wait"] for v in values]),
        final_without_readback_wait=stats([v["final"] - v["ack_to_readback"] for v in values]),
        final_without_both_waits=stats([v["final"] - v["decision_wait"] - v["ack_to_readback"]
                                        for v in values]),
    )


def _deadline_misses(values, limit, stages):
    """Locate the interval containing the deadline, without attributing its cause."""
    counts = dict.fromkeys(stages, 0)
    for row in values:
        elapsed = 0
        for stage in stages:
            elapsed += row[stage]
            if elapsed >= limit:
                counts[stage] += 1
                break
    return counts


def _deadline_gap(values, key, limit):
    """Whole milliseconds to save on late turns. No estimate for video bounds."""
    gaps = [v[key] - limit + 1 for v in values if v[key] >= limit]
    return dict(missed=len(gaps), minimum_ms=min(gaps, default=None),
                median_ms=median(gaps) if gaps else None, maximum_ms=max(gaps, default=None))


def _prewrite_read_budget(values, limit):
    """How far could erasing measured pre-write reads move each ACK?

    Collapse just the two disjoint field trace intervals, with every gap,
    independent probe and other cost otherwise fixed. This is an optimistic
    sensitivity check, not a prediction or permission to drop a live check.
    The concurrent model-input observation and later polls are outside it.
    """
    actual = [v["enter_to_ack"] for v in values]

    def estimate(*reads):
        durations = [sum(v[k] for k in reads) for v in values]
        projected = [t - dt for t, dt in zip(actual, durations, strict=True)]
        remaining = [t - limit + 1 for t in projected if t >= limit]
        return dict(median_read_ms=median(durations), median_ack_ms=median(projected),
                    newly_below=sum(t >= limit > p for t, p in zip(actual, projected, strict=True)),
                    still_late=len(remaining), median_remaining_ms=median(remaining) if remaining else None)

    return dict(turns=len(actual), limit_exclusive_ms=limit, actual_below=sum(t < limit for t in actual),
                estimate_without_first=estimate("first_read"),
                estimate_without_second=estimate("second_read"),
                estimate_without_both=estimate("first_read", "second_read"))


def _ack_deadline(values, limit):
    """Locate each missed ACK deadline on the measured critical path.

    Classify the last millisecond of the budget, so an ACK at the exact
    limit misses the strict target. Model work that ran during entry is
    already included in that span. Keep the no-entry estimate separate.
    """
    stages = ("to_plugin", "setup", "decision_wait", "decision_to_send", "write_rtt")
    without_entry = [v["enter_to_ack"] - v["to_plugin"] for v in values]
    return dict(limit_exclusive_ms=limit, missed_by_stage=_deadline_misses(values, limit, stages),
                estimate_without_entry=dict(median_ms=median(without_entry),
                                            below=sum(t < limit for t in without_entry)))


def _live_feedback_budget(rows, limit):
    """Reconstruct the read notice in an office-local browser on the server clock.

    The frame timestamp is from the employee browser, never the driver. The
    graph timestamp marks the call into the stream writer, not a network send.
    Durations up to that boundary are rounded by the plugin.
    """
    spans = []
    for row in rows:
        metrics, dom = row["metrics"], row["dom"]
        edge = row.get("edge", {})
        if ("live_read_lag_ms" not in metrics or "state_read" not in edge
                or row.get("correlated_id") is not True):
            continue
        notice = _ms(row, "entry_ms") - _ms(metrics, "graph_read_lead_ms")
        ready = notice - _ms(metrics, "live_read_lag_ms")
        start = ready - _ms(metrics, "room_read")
        sent, frame = _ms(edge, "user_turn"), _ms(edge, "state_read")
        text, paint = _ms(dom, "progress"), _ms(dom, "painted")
        if not sent <= start <= ready <= notice <= frame <= text <= paint:
            raise ValueError("inconsistent local read notification")
        spans.append(dict(enter_to_read_start=start, room_read=ready - start, ready_to_notice=notice - ready,
                          notice_to_frame=frame - notice, frame_to_paint=paint - frame,
                          enter_to_ready=ready, enter_to_notice=notice, enter_to_frame=frame, enter_to_paint=paint))
    if not spans:
        return None
    phases = ("enter_to_read_start", "room_read", "ready_to_notice", "notice_to_frame", "frame_to_paint")
    return dict(measured=len(spans), unmeasured=len(rows) - len(spans),
                missed_by_stage=_deadline_misses(spans, limit, phases),
                median_ms={k: median(t[k] for t in spans) for k in spans[0]},
                below_limit={k: sum(t[k] < limit for t in spans)
                             for k in ("enter_to_ready", "enter_to_notice", "enter_to_frame", "enter_to_paint")})


def _latency_budget(values, ack_limit):
    """Partition elapsed time, counting each millisecond only once per turn."""
    stages = ("to_plugin", "setup", "decision_wait", "decision_to_send", "write_rtt",
              "ack_to_readback", "readback_to_paint")
    milestones = ("first_progress", "enter_to_send", "enter_to_ack", "enter_to_banner",
                  "enter_to_readback", "final")
    # Model work overlaps setup. It is measured separately from these elapsed
    # spans. Medians of the individual spans need not add up to median latency.
    for v in values:
        if min(v[k] for k in stages) < 0 or sum(v[k] for k in stages) != v["final"]:
            raise ValueError("inconsistent power latency budget")
    estimates = _wait_sensitivity(values)
    # Each capture starts with ON and restores with OFF. Order and action are
    # confounded, so report matched comparisons without inferring a cause.
    first, second = values[::2], values[1::2]
    order = {}
    for k in ("to_plugin", "inference", "enter_to_ack", "final"):
        deltas = [a[k] - b[k] for a, b in zip(first, second, strict=True)]
        order[k] = dict(first_on_median_ms=median(v[k] for v in first),
                        second_off_median_ms=median(v[k] for v in second),
                        first_slower=sum(delta > 0 for delta in deltas),
                        paired_delta_median_ms=median(deltas))
    return dict(
        ack_deadline=_ack_deadline(values, ack_limit),
        stage_totals_ms={k: sum(v[k] for v in values) for k in stages},
        paired_timings=order,
        decision_split=_decision_split(values),
        subsecond={k: sum(v[k] < 1000 for v in values) for k in milestones},
        readback_over_one_second=sum(v["ack_to_readback"] > 1000 for v in values),
        wait_sensitivity_ms=estimates,
        instant_readback_estimate=estimates["final_without_readback_wait"],
    )


def _read_windows(rows):
    """Report observed poll starts. A delayed earlier poll may also land here."""
    slots, first_changes, following = [], 0, []
    for row in rows:
        starts = [end - duration - row["ack"] for end, duration in row["trace"][3:]]
        candidates = [i for i, start in enumerate(starts) if 740 <= start < 900]
        if len(candidates) != 1:
            continue
        i, = candidates
        slots.append(row["trace"][i + 3][1])
        if i == len(starts) - 1:
            first_changes += 1
        else:
            following.append(starts[i + 1])
    return dict(turns_with_one_poll=len(slots), first_changed=first_changes,
                median_read_ms=median(slots) if slots else None,
                latest_next_start_ms=max(following, default=None))


def _poll_budget(rows, values):
    """Split the time to a verified state without treating all gaps as removable.

    A read that still returned the prior value rules out simply assuming
    success at an earlier poll. Its start, not its end, is the conservative
    reference. Do not infer the actual switching instant from either read.
    """
    polls = [len(r["trace"]) - 3 for r in rows]
    totals = dict(before_prior_start=0, prior_read=0, last_gap=0, changed_read=0)
    gap_only, collapsed = [], []
    for count, v in zip(polls, values, strict=True):
        prior = v["observation_window"] - v["gap_before_final"] - v["final_read"]
        if prior < 0 or (count == 1 and (prior or v["ack_to_prior_read_start"])):
            raise ValueError("inconsistent last poll window")
        totals["before_prior_start"] += v["ack_to_prior_read_start"]
        totals["prior_read"] += prior
        totals["last_gap"] += v["gap_before_final"]
        totals["changed_read"] += v["final_read"]
        # In reality moving the last poll earlier can give the old value.
        gap_only.append(v["final"] - v["gap_before_final"])
        collapsed.append(v["without_final_window"])
    if sum(totals.values()) != sum(v["ack_to_readback"] for v in values):
        raise ValueError("inconsistent readback budget")
    return dict(turns=len(values), first_read_changed=polls.count(1), median_polls=median(polls),
                total_ms=totals, median_gap_ms=median(v["gap_before_final"] for v in values),
                zero_last_gap_median_final_ms=median(gap_only),
                zero_last_gap_subsecond=sum(t < 1000 for t in gap_only),
                zero_window_median_final_ms=median(collapsed),
                zero_window_subsecond=sum(t < 1000 for t in collapsed))


def _field_records(field, count):
    records = field["records"]
    if (field["same"] is not True or _ms(field, "hardware_writes") != 0
            or not isinstance(records, list) or len(records) != count):
        raise ValueError("incomplete field evidence")
    return records


def align_field_trace(row, offsets):
    """Use the worker's monotonic clock for intervals inside one execution.

    Wall times truncate to milliseconds, while durations are rounded. A
    read immediately following an ACK can appear to start before it. Only
    use an independent, matching sequence from the ledger. Keep the ACK and
    final observation fixed and run the normal ordering checks afterwards.
    """
    wall = row["trace"]
    if (not isinstance(wall, list) or not isinstance(offsets, list)
            or len(wall) < 4 or len(wall) != len(offsets)):
        raise ValueError("incomplete field trace")
    ack = _ms(row, "ack")
    trace = []
    prior_end = 0
    for pair, offset in zip(wall, offsets, strict=True):
        if (not isinstance(pair, list) or not isinstance(offset, list)
                or len(pair) != 2 or len(offset) != 2 or any(type(x) is not int for x in pair + offset)
                or min(pair) < 0 or offset[1] != pair[1] or abs(ack + offset[0] - pair[0]) > 1
                or pair[0] < prior_end):
            raise ValueError("inconsistent field trace")
        trace.append([ack + offset[0], offset[1]])
        prior_end = pair[0]
    if trace[2] != wall[2] or trace[-1] != wall[-1]:
        raise ValueError("mismatched field anchors")
    return {**row, "trace": trace}


def _field_spans(rows, values, field):
    """Cross-check the field monotonic clock against three wall-clock events.

    The sidecar is extracted in pair order from matching ledger receipts.
    Only elapsed times and sample counts leave the office. Differences of
    rounded offsets from the two clocks may disagree by one millisecond.
    """
    records = _field_records(field, len(rows))
    upstream, setup, preflight, prepared = [], [], [], []
    for row, value, record in zip(rows, values, records, strict=True):
        times = None
        if isinstance(record, list) and len(record) == 6:
            # The instrumented worker reports the start of the first
            # read. Older ledgers report its end, without a preflight.
            times, start, *rest = record
            # An early identity check overlaps the model call. Its post-decision
            # span does not measure the individual name and UDP probes.
            early = isinstance(times, dict) and set(times) == {"both", "to_worker"}
            key = "prepared_identity_ms" if early else "preflight_ms"
            if (not isinstance(times, dict) or not (early or set(times) == {"names", "probe", "both", "to_worker"})
                    or any(type(v) is not int or not 0 <= v <= 60_000 for v in times.values())
                    or (not early and max(times["names"], times["probe"]) > times["both"])
                    or ("preflight_ms" in row and "prepared_identity_ms" in row)
                    or times != row.get(key) or any(type(v) is not int for v in row[key].values())
                    or type(start) is not int or start < 0):
                raise ValueError("invalid field preflight")
            record = [start + value["first_read"], *rest]
        if (not isinstance(record, list) or len(record) != 5
                or any(type(v) is not int or v < 0 for v in record)):
            raise ValueError("invalid field offsets")
        first, ack, write, observed, count = record
        before = value["decision_to_send"] + write - ack
        initial = first - value["first_read"]
        if (count != len(row["trace"]) or write != value["write_rtt"] or min(before, initial) < 0
                or not first <= ack - write <= ack < observed
                or abs(ack - first - (row["ack"] - row["trace"][0][0])) > 1
                or abs(observed - ack - value["ack_to_readback"]) > 1):
            raise ValueError("inconsistent field offsets")
        if times is not None:
            if times["both"] + times["to_worker"] > before + 1:
                raise ValueError("field preflight exceeds the upstream interval")
            (prepared if early else preflight).append(times)
        upstream.append(before)
        setup.append(initial)
    result = dict(turns=len(upstream), median_decision_to_field_ms=median(upstream),
                  max_decision_to_field_ms=max(upstream), over_one_second=sum(v > 1000 for v in upstream),
                  median_field_to_first_read_ms=median(setup))
    if preflight:
        result["preflight_turns"] = len(preflight)
        result["median_preflight_ms"] = {k: median(t[k] for t in preflight) for k in preflight[0]}
    if prepared:
        result["prepared_identity_turns"] = len(prepared)
        result["median_prepared_identity_ms"] = {k: median(t[k] for t in prepared) for k in prepared[0]}
    return result


def _sampled_timing(values):
    """Use only pairs with both browser traffic and service samples.

    Include unexpected endpoints too. Filtering on the observed route would
    bias a check for extra hops. These estimates remove all exposed model
    call overhead and the entire gateway write RTT, including processing.
    State propagation, polling and render time remain measured as before.
    """
    result = {"turns": len(values)}
    if not values:
        return result
    fields = ("inference", "calls_excluding_inference", "write_rtt", "enter_to_ack",
              "ack_to_readback", "final", "optimistic_saving", "optimistic_final")
    result["median_ms"] = {k: median(v[k] for v in values) for k in fields}
    result["decision_split"] = _decision_split(values)
    result["wait_sensitivity_ms"] = _wait_sensitivity(values)
    result["optimistic_fastest_final_ms"] = min(v["optimistic_final"] for v in values)
    result["optimistic_subsecond_final"] = sum(v["optimistic_final"] < 1000 for v in values)
    result["prior_poll_started_after_1s"] = sum(v["ack_to_prior_read_start"] >= 1000 for v in values)
    result["prior_poll_started_after_2s"] = sum(v["ack_to_prior_read_start"] >= 2000 for v in values)
    return result


def _response_targets(rows, values, optical):
    """Evaluate each restored turn. Readback time cannot date a physical transition.

    Optional private evidence is keyed to the original Enter timestamp and
    direction. Supply adjacent frame timestamps surrounding the keypress and
    light change in one continuous recording, in microseconds on its own clock.
    No clock value, frame time or identifying information is returned.
    """
    def exact(name, limit):
        observations = [v[name] for v in values]
        return dict(limit_exclusive_ms=limit, measured=len(observations),
                    below=sum(t < limit for t in observations), median_ms=median(observations))

    light = dict(limit_exclusive_ms=1000, measured=0, below=0, at_or_above=0, uncertain=0, missing=len(rows))
    if optical is not None:
        if not isinstance(optical, list):
            raise ValueError("expected an array of frame observations")
        expected = {}
        for r in rows:
            if "clock" in r:
                key = _ms(r, "clock")
                if not key or key in expected:
                    raise ValueError("ambiguous capture clock")
                expected[key] = r["open"]
        fields = ("press_before_us", "press_after_us", "change_before_us", "change_after_us")
        for observation in optical:
            if (not isinstance(observation, dict)
                    or observation.keys() != {"clock", "open", "source", *fields}
                    or observation["source"] != "same_video"):
                raise ValueError("expected same-video frame observations")
            key = _ms(observation, "clock")
            if key not in expected or expected.pop(key) is not observation["open"]:
                raise ValueError("unmatched optical evidence")
            start, pressed, unchanged, changed = (observation[k] for k in fields)
            if (any(type(observation[k]) is not int for k in fields)
                    or not 0 <= start < pressed <= unchanged < changed):
                raise ValueError("invalid optical time bounds")
            # A lower bound under the target alone is insufficient for a pass.
            limit = light["limit_exclusive_ms"] * 1000
            if changed - start < limit:
                light["below"] += 1
            elif unchanged - pressed >= limit:
                light["at_or_above"] += 1
            else:
                light["uncertain"] += 1
            light["measured"] += 1
            light["missing"] -= 1
    return dict(restored_turns=len(rows), first_progress=exact("first_progress", 200),
                gateway_ack=exact("enter_to_ack", 800), optical_change=light)


def _restored_rows(captures):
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
    return rows, networks


def summarize(captures, *, field=None, field_trace=None, optical=None):
    rows, networks = _restored_rows(captures)
    if field_trace is not None:
        offsets = _field_records(field_trace, len(rows))
        rows = [align_field_trace(r, t) for r, t in zip(rows, offsets, strict=True)]
    values = [measure(r) for r in rows]
    sampled_rows = [r for r in rows if "sample" in r]
    sampled = [v for r, v in zip(rows, values, strict=True) if "sample" in r]
    targets = _response_targets(rows, values, optical)
    result = dict(
        turns=len(rows),
        response_targets=targets,
        needed_on_missed_turns={
            name: _deadline_gap(values, key, targets[name]["limit_exclusive_ms"])
            for name, key in (("first_progress", "first_progress"), ("gateway_ack", "enter_to_ack"))
        },
        sampled_timing=_sampled_timing(sampled),
        prewrite_read_budget=_prewrite_read_budget(values, targets["gateway_ack"]["limit_exclusive_ms"]),
        readback_budget=_poll_budget(rows, values),
        sampled_readback_budget=_poll_budget(sampled_rows, sampled) if sampled else {"turns": 0},
        budget=_latency_budget(values, targets["gateway_ack"]["limit_exclusive_ms"]),
        poll_start_740_to_900_ms=_read_windows(rows),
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
    admission = admission_summary(rows)
    if admission is not None:
        result["admission"] = admission
    feedback = _live_feedback_budget(rows, targets["first_progress"]["limit_exclusive_ms"])
    if feedback is not None:
        result["live_feedback"] = feedback
    if field is not None:
        result["field"] = _field_spans(rows, values, field)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--field-timing", type=Path,
                        help="private matched receipt offsets in the same order as the captures")
    parser.add_argument("--field-trace", type=Path,
                        help="private monotonic sample offsets from each matching write ACK")
    parser.add_argument("--optical", type=Path,
                        help="private same-video frame bounds per matched Enter event (see _response_targets)")
    args = parser.parse_args()
    try:
        field = json.loads(args.field_timing.read_bytes()) if args.field_timing else None
        if args.field_timing and not isinstance(field, dict):
            raise ValueError("invalid field evidence")
        trace = json.loads(args.field_trace.read_bytes()) if args.field_trace else None
        if args.field_trace is not None and not isinstance(trace, dict):
            raise ValueError("invalid field trace")
        optical = json.loads(args.optical.read_bytes()) if args.optical else None
        if args.optical is not None and not isinstance(optical, list):
            raise ValueError("invalid optical observations")
        result = summarize((json.loads(p.read_bytes()) for p in args.captures),
                           field=field, field_trace=trace, optical=optical)
    except (OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete, restored office lamp captures")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
