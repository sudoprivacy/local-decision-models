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

if __package__:
    from .report_office_lamp_latency import completed_queries
else:
    from report_office_lamp_latency import completed_queries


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


def _field_trace(row, *, earliest):
    """Validate [end from Enter, read duration] pairs including the zero-duration ACK marker."""
    trace = row["trace"]
    if not isinstance(trace, list) or len(trace) < 4:
        raise ValueError("incomplete power trace")
    previous = earliest
    for i, pair in enumerate(trace):
        if not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int or x < 0 for x in pair):
            raise ValueError("invalid power trace point")
        end, duration = pair
        if i == 2:
            if end != row["ack"] or duration or previous > row["send"]:
                raise ValueError("inconsistent power acknowledgement")
        elif end - duration < previous:
            raise ValueError("out-of-order power trace")
        previous = end
    if previous != row["observed"]:
        raise ValueError("inconsistent power observation")
    return trace


def _before_send(row, parts):
    """Partition the decision-to-send span of a verified absolute-power turn.

    Field trace pairs are [end relative to Enter, read duration]. The third
    pair is the write acknowledgement with duration zero, not a third read.
    Gaps include other work (e.g. name verification), not just idle time.
    """
    trace = _field_trace(row, earliest=row["send"] - parts["decision_to_send"])
    (first, read1), (second, read2) = trace[:2]
    decision = row["send"] - parts["decision_to_send"]
    return dict(decision_to_first_read=first - read1 - decision, first_read=read1,
                between_reads=second - read2 - first, second_read=read2,
                last_read_to_send=row["send"] - second)


def _listener_pairs(capture):
    """Compare two observations of the same lamp, anchored to this machine's clock."""
    note = capture["notification"]
    rows = capture["records"]
    updates = note["updates"]
    if (capture["listener_ready"] is not True or _ms(capture, "listener_exit") != 0
            or note["closed"] is not False or _ms(note, "unknown") or not isinstance(updates, list)
            or _ms(note, "matches") != len(rows) or len(updates) != len(rows) or not rows):
        raise ValueError("incomplete listener capture")

    def unpack(pair):
        if (not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not int
                or pair[0] <= 0 or type(pair[1]) is not bool):
            raise ValueError("invalid lamp event")
        return pair

    initial, = note["scan"]
    start, state = unpack(initial)
    limit = start + _ms(note, "duration")
    previous = start
    pairs = []
    for row, event in zip(rows, updates, strict=True):
        stamp, observed_power = unpack(event)
        clock = _ms(row, "clock")
        if (observed_power is not row["open"] or observed_power is state or clock < previous
                or not clock + row["send"] <= stamp <= limit):
            raise ValueError("ambiguous lamp event")
        # A push can precede the ACK. Never move it forward or imply it was the ACK.
        pairs.append((stamp - clock - row["ack"], stamp - clock - row["observed"]))
        state = observed_power
        previous = max(stamp, clock + row["dom"]["finalPaint"])
    if state is not initial[1]:
        raise ValueError("listener did not observe restoration")
    return pairs


def _network_sample(capture):
    """Describe only observed endpoints. A sample gap can hide a short connection."""
    traffic = capture["traffic"]
    rows = capture["records"]
    http, ws, other = (_ms(traffic, k) for k in ("http", "ws", "off_host"))
    if not http or not ws or other > http + ws or capture.get("monitor_error"):
        raise ValueError("invalid office network capture")
    result = dict(browser_http=http, browser_ws=ws, browser_off_host=other, sampled_turns=0,
                  samples=0, link_local_model_ssh=0, max_gap_ms=0)
    if not any("sample" in r for r in rows):
        return result
    for row in rows:
        sample = row.get("sample")
        if not isinstance(sample, dict) or not isinstance(sample.get("links"), dict):
            raise ValueError("incomplete network samples")
        n, gap = _ms(sample, "samples"), _ms(sample, "gap")
        links = sample["links"]
        if not n or not gap or any(_ms(links, k) > n for k in links):
            raise ValueError("invalid network samples")
        result["sampled_turns"] += 1
        result["samples"] += n
        result["link_local_model_ssh"] += links.get("model_link_ssh", 0)
        result["max_gap_ms"] = max(result["max_gap_ms"], gap)
    return result


def summarize(captures):
    buckets = {"query": [], "lamp_power": []}
    progress = {key: [] for key in buckets}
    ack_paint = []
    before_send = []
    paired = []
    networks = []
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
            if writes and "trace" in row:
                before_send.append(_before_send(row, parts))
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
        if any(k in capture for k in ("listener_ready", "listener_exit", "notification")):
            if not writes or not isinstance(capture.get("notification"), dict):
                raise ValueError("missing power listener result")
            paired.extend(_listener_pairs(capture))
        if "traffic" in capture or any("sample" in row for row in records):
            networks.append(_network_sample(capture))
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
            if before_send:
                summary["before_send"] = {
                    "count": len(before_send),
                    "median_ms": {k: median(part[k] for part in before_send) for k in before_send[0]},
                }
            if paired:
                delays, differences = zip(*paired, strict=True)
                summary["paired_listener"] = {
                    "count": len(paired),
                    "ack_to_push_median_ms": median(delays),
                    "push_minus_poll_median_ms": median(differences),
                    "poll_first": sum(delta > 0 for delta in differences),
                    "push_first": sum(delta < 0 for delta in differences),
                    "same_millisecond": differences.count(0),
                }
        result[name] = summary
    if networks:
        result["network"] = {
            "browser_captures": len(networks),
            **{k: (max if k == "max_gap_ms" else sum)(n[k] for n in networks) for k in networks[0]},
        }
    if not result:
        raise ValueError("no captures")
    return result


def _signed_turn(row, *, ack_only=False):
    """One verified, same-host browser turn with a signed pre-command sample."""
    dom = row["dom"]
    if (any(row.get(k) is not True for k in (
        "submitted", "state_verified", "signed_baseline", "correlated_id",
        "provisional_saved", "confirmed_saved", "owner_push",
    )) or dom.get("failed") is not False or row.get("no_anchor") or row.get("ui_error")
            or dom.get("visible") != "visible" or dom.get("visibleEnd") != "visible"):
        raise ValueError("missing verified lamp delivery")
    send, ack, observed = (_ms(row, key) for key in ("send", "ack", "observed"))
    # An older capture can lack the first receipt paint. It can still
    # substantiate the gateway budget. Never infer a paint from insertion.
    receipt = None if ack_only and "receiptPaint" not in dom else _ms(dom, "receiptPaint")
    provisional, final = (_ms(dom, k) for k in ("provisionalPaint", "finalPaint"))
    push = _ms(row["ws"], "final_push")
    if ((receipt is not None and receipt > final)
            or not (send <= ack <= observed <= push <= final and ack <= provisional <= final)):
        raise ValueError("out-of-order delivery")

    # A transient status may be replaced by the persisted provisional
    # answer before it paints. Never infer a paint from DOM insertion alone.
    first_ack = provisional
    if "ackPaint" in dom:
        painted = _ms(dom, "ackPaint")
        if not (ack <= _ms(dom, "ack") <= painted <= final
                and ack <= _ms(row["ws"], "power_ack") <= painted):
            raise ValueError("unanchored gateway status paint")
        first_ack = min(painted, provisional)
    trace = _field_trace(row, earliest=0)
    if trace[0][1] != 0 or trace[1][1] != _ms(row, "fresh_ms"):
        raise ValueError("signed check does not match the field trace")
    polls = trace[3:]
    busy = sum(duration for _, duration in polls)
    # Only the field trace provides a single strict clock for individual polls.
    # The gaps are scheduled waits plus any other work, not gateway latency.
    return {
        "key_to_receipt": receipt,
        "key_to_recheck_start": trace[1][0] - trace[1][1],
        "key_to_send": send,
        "key_to_ack": ack,
        "key_to_provisional": provisional,
        "key_to_first_ack_paint": first_ack,
        "ack_to_first_ack_paint": first_ack - ack,
        "key_to_changed_read": observed,
        "key_to_push": push,
        "key_to_final_paint": final,
        "pre_write_recheck": trace[1][1],
        "write_round_trip": ack - send,
        "ack_to_changed_read": observed - ack,
        "polls_busy": busy,
        "ack_to_first_poll_start": polls[0][0] - polls[0][1] - ack,
        "unchanged_polls_busy": busy - polls[-1][1],
        "confirming_poll": polls[-1][1],
        "between_ack_and_change_outside_polls": observed - ack - busy,
        "changed_read_to_owner_push": push - observed,
        "owner_push_to_final_paint": final - push,
        "changed_read_to_final_paint": final - observed,
    }, polls


def _distribution(values):
    values = sorted(values)
    return {"median": median(values), "p90": values[-1 - len(values) // 10]}


def _poll_coverage(counts):
    """Count actual confirmations at the existing times, with no rescheduling.

    A read is a complete field observation, not a packet. A turn that needed
    more reads would still be unverified at the cutoff. It did not fail.
    """
    return {
        "polls_per_turn": _distribution(counts),
        "confirmed_within_first_n_polls": {
            str(n): sum(count <= n for count in counts) for n in (1, 2, 3, 4, 8)
        },
    }


def _read_paths(row, polls):
    """Match the browser's optional field records to the verified trace in order."""
    if "read_paths" not in row:
        return []
    paths = row["read_paths"]
    if not isinstance(paths, list) or len(paths) != len(polls):
        raise ValueError("incomplete read paths")
    result = []
    for index, (path, (_, duration)) in enumerate(zip(paths, polls, strict=True)):
        # Only the last read can establish a change, and a node-only probe
        # can never establish it even if its timing matches the trace.
        stale = index < len(polls) - 1
        if (not isinstance(path, dict) or path.get("same") is not stale
                or _ms(path, "cost") != duration or not isinstance(path.get("parts"), dict)
                or (not stale and "unchanged_ms" in path["parts"])):
            raise ValueError("read path disagrees with the verified trace")
        item = {"read_ms": duration, "readback_ms": path["parts"]}
        if path.get("probe_ms") is not None:
            item["probe_ms"] = _ms(path, "probe_ms")
        result.append(item)
    return result


def _early_poll_cost(groups, limit):
    """Separate stale work from time to the next scheduled observation.

    Exclude turns already confirmed by the cutoff. A gap after a stale
    response is recorded time, not a prediction of savings if it is removed.
    """
    stale = [reads for reads in groups if len(reads) > limit]
    busy = [sum(duration for _, duration in reads[:limit]) for reads in stale]
    gaps = [reads[limit][0] - reads[limit][1] - reads[limit - 1][0] for reads in stale]
    return {
        "still_unconfirmed_turns": len(stale),
        "stale_polls": limit * len(stale),
        "stale_read_ms": _distribution(busy) if busy else None,
        "stale_read_total_ms": sum(busy),
        "gap_to_next_read_ms": _distribution(gaps) if gaps else None,
        "shortest_gap_ms": min(gaps, default=None),
    }


def _signed_control(row):
    """Break down the plugin's submit-to-ACK duration, not time from Enter.

    The plugin stops its timer on the ACK header. The field trace ends at
    the gateway reply, before the header. Subtract enclosed durations only,
    never align the two clocks or claim the remainder is network latency.
    Room collection starts alongside scene scoring and is not added to it.
    """
    metrics = row.get("metrics", {})
    if not isinstance(metrics, dict):
        raise ValueError("invalid plugin timing")
    if "control_to_ack" not in metrics:
        return None
    keys = ("room_read", "scene_catalog", "room_model")
    identity = row.get("prepared_identity_ms")
    if (not all(k in metrics for k in keys) or "verify_ms" not in row
            or not isinstance(identity, dict) or not {"both", "to_worker"} <= identity.keys()):
        raise ValueError("incomplete signed control timing")
    room, scene, model = (_ms(metrics, key) for key in keys)
    control = _ms(metrics, "control_to_ack")
    # _signed_turn already verified ordering and duration against fresh_ms.
    (signed_end, _), (check_end, check_ms) = row["trace"][:2]
    spans = dict(
        identity_claim=_ms(identity, "both"),
        identity_to_worker=_ms(identity, "to_worker"),
        signed_verification=_ms(row, "verify_ms"),
        signed_to_recheck=check_end - check_ms - signed_end,
        live_recheck=check_ms,
        recheck_to_send=row["send"] - check_end,
        write_round_trip=row["ack"] - row["send"],
    )
    other = control - sum(spans.values())
    if other < 0 or spans["signed_verification"] > signed_end:
        raise ValueError("inconsistent signed control timing")
    return dict(room_read=room, scene_request=scene, room_request=model,
                model_requests=scene + model, plugin_submit_to_ack=control,
                **spans, other_control=other)


def _control_report(rows, total):
    return {
        "timed_turns": len(rows),
        "untimed_turns": total - len(rows),
        "room_read_no_longer_than_scene": sum(r["room_read"] <= r["scene_request"] for r in rows),
        "ms": {k: _distribution(r[k] for r in rows) for k in rows[0]} if rows else None,
    }


def _deadline_report(rows, *, deadline=1000):
    """Locate the missing milestone at a strict same-host deadline.

    A gateway ACK and its first paint can both arrive before the changed
    reading. The paint is not a prerequisite for a changed reading. Classify
    each chain independently, including values exactly on the deadline.
    """
    def counts(steps):
        buckets = dict.fromkeys([name for _, name in steps] + ["complete"], 0)
        for row in rows:
            first_missing = next((name for field, name in steps if row[field] >= deadline), "complete")
            buckets[first_missing] += 1
        return buckets

    ack = ("key_to_ack", "awaiting_ack")
    return {
        "under_ms": deadline,
        "ack_display": counts([ack, ("key_to_first_ack_paint", "awaiting_ack_paint")]),
        "provisional_display": counts([ack, ("key_to_provisional", "awaiting_provisional_paint")]),
        "earlier_status_paints": sum(row["key_to_first_ack_paint"] < row["key_to_provisional"] for row in rows),
        "verified_display": counts([
            ack,
            ("key_to_changed_read", "awaiting_changed_read"),
            ("key_to_push", "awaiting_owner_push"),
            ("key_to_final_paint", "awaiting_final_paint"),
        ]),
        # These two durations exclude the entire path to gateway acceptance.
        # Preserve actual post-ACK delays. They cannot date physical switching.
        "ack_to_verified_paint_ms": _distribution(row["key_to_final_paint"] - row["key_to_ack"]
                                                   for row in rows),
        "ack_to_changed_read_under_deadline": sum(row["ack_to_changed_read"] < deadline for row in rows),
        "ack_to_verified_paint_under_deadline": sum(
            row["key_to_final_paint"] - row["key_to_ack"] < deadline for row in rows
        ),
    }


def _prewrite_budget(rows):
    """Hold all other work fixed and remove only the measured final recheck.

    Room collection overlaps scoring. Subtracting that too would count time
    twice. This is a per-turn sensitivity estimate, never a measured speedup.
    """
    estimates = [x["key_to_ack"] - x["pre_write_recheck"] for x in rows]
    return {
        "estimated_ack_ms_if_recheck_free": _distribution(estimates),
        "estimated_under_800_ms_if_recheck_free": sum(ms < 800 for ms in estimates),
        "already_at_or_over_800_ms_when_recheck_started": sum(
            x["key_to_recheck_start"] >= 800 for x in rows
        ),
    }


def _readback_budget(rows, groups, first_stale_paths):
    """Cost of polling versus when an explicit change was actually seen.

    Keep later poll starts fixed. Making stale probes free cannot advance a
    scheduled confirming poll. Even a free confirming read still has to wait
    for its slot. This sensitivity check does not predict device timing.
    """
    next_starts = []
    late_stale = 0
    estimates = []
    for row, polls in zip(rows, groups, strict=True):
        estimates.append(row["key_to_final_paint"] - row["confirming_poll"])
        if len(polls) > 1:
            next_starts.append(polls[1][0] - polls[1][1] - row["key_to_ack"])
            late_stale += polls[-2][0] - polls[-2][1] >= 1000
    return {
        "first_read_already_changed": len(rows) - len(next_starts),
        "first_stale_queries": {
            **completed_queries(first_stale_paths),
            "polls_without_paths": len(next_starts) - len(first_stale_paths),
        },
        "ack_to_second_poll_start_ms": _distribution(next_starts) if next_starts else None,
        "old_poll_started_at_or_after_1s_from_enter": late_stale,
        "estimated_final_paint_ms_if_polls_free_at_fixed_starts": _distribution(estimates),
        "estimated_under_1s_if_polls_free_at_fixed_starts": sum(ms < 1000 for ms in estimates),
    }


def _receipt_delivery(row):
    """Partition the delay *after* a changed reading using dashboard offsets.

    The browser capture has already rebased accepted_at_ms to Enter. All
    other marks are cumulative monotonic offsets from dashboard acceptance.
    There is no mark between appending the receipt and the push arriving.
    """
    marks = row.get("stages", {})
    if not isinstance(marks, dict):
        raise ValueError("invalid delivery timing")
    if not marks:
        return None  # Earlier releases only captured the overall delay.
    phases = ("worker", "session_lock", "thread_lock", "access", "employee", "agent", "history", "checked")
    if not all(k in marks for k in ("accepted_at_ms", *phases)):
        raise ValueError("incomplete delivery timing")
    origin = _ms(marks, "accepted_at_ms")
    if not row["ack"] <= origin <= row["observed"]:
        raise ValueError("unmatched gateway acceptance")
    times = [origin + _ms(marks, k) for k in phases]
    push = row["ws"]["final_push"]
    points = [row["observed"], *times, push, row["dom"]["finalPaint"]]
    if points != sorted(points):
        raise ValueError("out-of-order delivery phases")
    worker, _, locked, _, _, agent, history, checked = times
    return {
        "read_to_worker_done": worker - row["observed"],
        "worker_done_to_locks": locked - worker,
        "locks_to_agent": agent - locked,
        "read_history": history - agent,
        "match_receipt": checked - history,
        "append_and_push": push - checked,
        "push_to_paint": row["dom"]["finalPaint"] - push,
    }


def _device_line(row):
    """Compare client send-to-event labels with the browser's Enter-to-frame clock.

    The start points differ. Show the absolute difference and the difference
    between intervals, without treating either as a lamp response or paint.
    """
    line = row["timing_line"]
    if (not isinstance(line, dict) or row.get("timing_line_error")
            or _ms(line, "count") != 1 or line.get("visible") is not True
            or line.get("match") is not True or line.get("transcript") is not False):
        raise ValueError("missing visible device timing line")
    values = line.get("ms")
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError("expected three device event offsets")
    accepted, read, ack = (_ms(values, i) for i in range(3))
    scope = row["scope"]
    if not isinstance(scope, list) or any(not isinstance(frame, list) or len(frame) != 5 for frame in scope):
        raise ValueError("invalid frame scope")
    # This capture format records the event kind and correlation flags, not
    # the employee, request id, or text. Do not infer a missing admission.
    selected = [f for f in scope if f[0] == "custom" or (f[0] == "execution.state" and f[4] is True)]
    if ([f[0] for f in selected] != ["execution.state", "custom", "custom"]
            or any(flag is not True for f in selected for flag in f[1:4])):
        raise ValueError("ambiguous device timing frames")
    edge = row["edge"]
    queued, initial, power = (_ms(edge, k) for k in ("execution.state", "state_read", "power_ack"))
    if not (accepted <= read <= ack and queued <= initial <= power <= row["dom"]["finalPaint"]
            and row["ack"] <= power):
        raise ValueError("inconsistent device event order")
    return {
        "client_to_accepted": accepted,
        "client_to_first_read": read,
        "client_to_ack_notice": ack,
        "max_abs_enter_frame_difference": max(abs(accepted - queued), abs(read - initial), abs(ack - power)),
        "max_abs_interval_difference": max(abs((read - accepted) - (initial - queued)),
                                           abs((ack - read) - (power - initial))),
    }


def _ack_budget(rows, *, deadline=800):
    """Compare observed paths, and estimate one stage at a time against faster turns.

    Model and control have distinct timers. The control timer stops at the
    plugin, slightly after gateway reply. The residual is therefore only a
    difference of durations, never a measured network or scheduler interval.
    """
    under, missed = [], []
    for ack, parts in rows:
        control = parts["plugin_submit_to_ack"]
        exchange = parts["write_round_trip"]
        models = parts["model_requests"]
        record = {
            "key_to_ack": ack,
            "key_to_send": ack - exchange,
            "model_requests": models,
            "scene_request": parts["scene_request"],
            "room_request": parts["room_request"],
            "room_read": parts["room_read"],
            "control_before_or_after_exchange": control - exchange,
            "live_recheck": parts["live_recheck"],
            "write_round_trip": exchange,
            "plugin_submit_to_ack_header": control,
            "ack_minus_models_and_control": ack - models - control,
            "ack_to_change": parts["change_delay"],
        }
        (under if ack < deadline else missed).append(record)

    def cohort(group):
        return {
            "turns": len(group),
            "ms": {k: _distribution(r[k] for r in group) for k in group[0]} if group else None,
            "room_read_no_longer_than_scene": sum(r["room_read"] <= r["scene_request"] for r in group),
        }

    # These are separate what-ifs. They overlap and cannot be added. Ignore
    # the initial room read, which can be hidden by the scene request.
    cases = {}
    if under and missed:
        for name in ("scene_request", "room_request", "model_requests", "write_round_trip",
                     "live_recheck", "control_before_or_after_exchange", "plugin_submit_to_ack_header"):
            baseline = median(r[name] for r in under)
            possible = 0
            for r in missed:
                saving = max(0, r[name] - baseline)
                # With aligned starts the parallel room read sets a floor on
                # the first stage. The second model request needs both.
                if name == "scene_request":
                    saving = min(saving, max(0, r[name] - r["room_read"]))
                elif name == "model_requests" and saving:
                    # Reduce the two calls proportionally. Only the first
                    # overlaps the room read. Neither grows in this estimate.
                    scene = r["scene_request"]
                    reduced_scene = scene * baseline / r[name]
                    overlap_lost = min(scene, r["room_read"]) - min(reduced_scene, r["room_read"])
                    saving -= overlap_lost
                possible += r["key_to_ack"] - saving < deadline
            cases[name] = {"reference_ms": baseline, "estimated_extra_under_deadline": possible}
    return {
        "deadline_ms": deadline,
        "under": cohort(under),
        "at_or_above": cohort(missed),
        "already_late_before_send": sum(r["key_to_send"] >= deadline for r in missed),
        "single_stage_estimates": cases or None,
    }


def signed_pairs(captures, *, ack_only=False):
    """Report only complete on/restore pairs, with no identifiers or message content."""
    rows = []
    delivery = []
    timing_lines = []
    budgets = []
    control = []
    intervals = []
    poll_groups = []
    read_paths = []
    first_stale_paths = []
    last_old_starts = []
    for capture in captures:
        records = capture["records"]
        if (capture["phase"] != "done" or capture["closed"] is not True or capture["restored"] is not True
                or _ms(capture, "hardware_writes") != 2 or not isinstance(records, list) or len(records) != 2
                or records[0]["open"] is not True or records[1]["open"] is not False):
            raise ValueError("expected an open and restore pair")
        if _ms(records[0], "clock") >= _ms(records[1], "clock"):
            raise ValueError("out-of-order pair")
        if any("timing_line" in r or "timing_line_error" in r for r in records):
            refreshed = capture.get("refresh")
            if (not isinstance(refreshed, dict) or refreshed.get("paired") is not True
                    or refreshed.get("clockCleared") is not True or not all("timing_line" in r for r in records)):
                raise ValueError("incomplete device timing pair")
            timing_lines.extend(_device_line(r) for r in records)
        for row in records:
            clock = _ms(row, "clock")
            measured, reads = _signed_turn(row, ack_only=ack_only)
            paths = _read_paths(row, reads)
            read_paths.extend(paths)
            if len(reads) > 1 and paths:
                first_stale_paths.append(paths[0])
            parts = _signed_control(row)
            if parts is not None:
                control.append(parts)
            if ack_only:
                if parts is None:
                    raise ValueError("missing signed control timing")
                budgets.append((measured["key_to_ack"], dict(parts, change_delay=measured["ack_to_changed_read"])))
            phases = _receipt_delivery(row)
            if phases is not None:
                delivery.append(phases)
            intervals.append((clock, clock + measured["key_to_final_paint"]))
            rows.append(measured)
            poll_groups.append(reads)
            if len(reads) > 1:
                # These captures end at the first changed power sample. A late
                # stale reply proves only when its query started, not how long
                # the lamp or gateway actually took to update.
                end, duration = reads[-2]
                last_old_starts.append(end - duration - row["ack"])
    intervals.sort()
    if any(a[1] >= b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("overlapping or repeated turns")
    if not rows:
        raise ValueError("missing power pairs")
    if ack_only:
        return _ack_budget(budgets)
    poll_counts = [len(group) for group in poll_groups]
    return {
        "device_timing_line": {
            "timed_turns": len(timing_lines),
            "untimed_turns": len(rows) - len(timing_lines),
            "ms": {k: _distribution(r[k] for r in timing_lines) for k in timing_lines[0]} if timing_lines else None,
        },
        "delivery_deadline": _deadline_report(rows),
        "prewrite_budget": _prewrite_budget(rows),
        "readback_budget": _readback_budget(rows, poll_groups, first_stale_paths),
        "signed_control": _control_report(control, len(rows)),
        "receipt_delivery": {
            "timed_turns": len(delivery),
            "untimed_turns": len(rows) - len(delivery),
            "ms": {k: _distribution(d[k] for d in delivery) for k in delivery[0]} if delivery else None,
        },
        "early_poll_cost": {str(n): _early_poll_cost(poll_groups, n) for n in (1, 2)},
        "turns": len(rows),
        "post_ack_polls": sum(poll_counts),
        "post_ack_queries": {
            **completed_queries(read_paths),
            "polls_without_paths": sum(poll_counts) - len(read_paths),
        },
        "first_poll_changed": poll_counts.count(1),
        **_poll_coverage(poll_counts),
        "old_poll_started_at_or_after_ms": {
            str(ms): sum(start >= ms for start in last_old_starts) for ms in (500, 1000, 2000)
        },
        "last_old_poll_start_ms": _distribution(last_old_starts) if last_old_starts else None,
        "ack_under_800_ms": sum(x["key_to_ack"] < 800 for x in rows),
        "ms": {k: _distribution(row[k] for row in rows) for k in rows[0]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ack-budget", action="store_true",
                      help="split verified pairs around the 800 ms gateway budget, including legacy receipt captures")
    mode.add_argument("--signed-pairs", action="store_true",
                      help="compare verified on/restore turns using signed baselines and owner pushes")
    args = parser.parse_args()
    try:
        report = signed_pairs if args.signed_pairs else summarize
        captures = (json.loads(p.read_bytes()) for p in args.captures)
        result = signed_pairs(captures, ack_only=True) if args.ack_budget else report(captures)
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete same-host office timing captures")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
