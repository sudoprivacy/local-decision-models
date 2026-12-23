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
    from .report_office_lamp_latency import completed_queries, validate_readback_paths
else:
    from report_office_lamp_latency import completed_queries, validate_readback_paths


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


def _signed_turn(row):
    """One verified, same-host browser turn with a signed pre-command sample."""
    dom = row["dom"]
    if (any(row.get(k) is not True for k in (
        "submitted", "state_verified", "signed_baseline", "correlated_id",
        "provisional_saved", "confirmed_saved", "owner_push",
    )) or dom.get("failed") is not False or row.get("no_anchor") or row.get("ui_error")
            or dom.get("visible") != "visible" or dom.get("visibleEnd") != "visible"):
        raise ValueError("missing verified lamp delivery")
    send, ack, observed = (_ms(row, key) for key in ("send", "ack", "observed"))
    receipt, provisional, final = (_ms(dom, k) for k in ("receiptPaint", "provisionalPaint", "finalPaint"))
    push = _ms(row["ws"], "final_push")
    if not (receipt <= final and send <= ack <= observed <= push <= final and ack <= provisional <= final):
        raise ValueError("out-of-order delivery")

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
        "key_to_changed_read": observed,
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


def signed_pairs(captures):
    """Report only complete on/restore pairs, with no identifiers or message content."""
    rows = []
    delivery = []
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
        for row in records:
            clock = _ms(row, "clock")
            measured, reads = _signed_turn(row)
            paths = _read_paths(row, reads)
            read_paths.extend(paths)
            if len(reads) > 1 and paths:
                first_stale_paths.append(paths[0])
            parts = _signed_control(row)
            if parts is not None:
                control.append(parts)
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
    poll_counts = [len(group) for group in poll_groups]
    return {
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


def _ack_received_ms(row):
    """Use browser receipt time when measured, and verify the observer independently.

    frame_ack_ms comes from the automation callback, which can run *after*
    the acknowledgement is painted. Both signals must match a single receipt.
    Older captures only have the callback and retain the stricter legacy order.
    """
    callbacks = row["frame_ack_ms"]
    if not isinstance(callbacks, list) or len(callbacks) != 1 or type(callbacks[0]) is not int:
        raise ValueError("missing or ambiguous acknowledgement callback")
    callback = callbacks[0]
    if "network_ms" not in row:
        return callback
    events = row["network_ms"]
    stamps = events.get("power_ack") if isinstance(events, dict) else None
    if not isinstance(stamps, list) or len(stamps) != 1 or type(stamps[0]) is not int:
        raise ValueError("missing or ambiguous network acknowledgement")
    received = stamps[0]
    if not _ms(row, "ack") <= received <= callback <= _ms(row, "observed"):
        raise ValueError("acknowledgement callback outside the power operation")
    return received


def _interactive_lamp(row, trace):
    """Keep a slow initial read even when its optional sub-timings are absent."""
    if row.get("owns_ack") is not True or row.get("owns_final") is not True:
        raise ValueError("missing same-turn receipts")
    start = trace[1][0] - trace[1][1]
    sent, ack, seen = (_ms(row, k) for k in ("send", "ack", "observed"))
    progress = _ms(row, "progress_ms")
    frame = _ack_received_ms(row)
    push, = row["push_ms"]
    if (type(frame) is not int or type(push) is not int or not sent <= ack <= frame <= progress
            or not ack < seen <= push):
        raise ValueError("invalid acknowledgement sequence")
    timing = row["office_room_timing"]
    wait = _ms(timing, "early_join_ms")
    if wait > start:
        raise ValueError("initial read wait exceeds pre-command interval")
    # early_join_ms measures time blocked on the read. room_read overlaps
    # other work and is deliberately never subtracted from the visible delay.
    metrics = {
        "room_read": _ms(timing, "room_read"),
        "room_read_wait": wait,
        "key_to_recheck_start": start,
        "pre_write_recheck": trace[1][1],
        "key_to_visible_ack": progress,
        "write_round_trip": ack - sent,
        "ack_to_changed_read": seen - ack,
        "estimated_visible_ack_if_join_free": progress - wait,
    }
    if row.get("paint_ms") is not None:
        paint = _ms(row, "paint_ms")
        if paint < max(progress, push):
            raise ValueError("invalid final delivery")
        metrics.update(key_to_final_paint=paint, changed_read_to_paint=paint - seen)
    return metrics


def interactive_pairs(captures):
    """Summarize one employee thread, including direct opens restored by a scene.

    Validate both physical writes. Only direct lamp requests have comparable
    first-read timings. A scene's member has a separate room-wide preflight.
    Sequence numbers are used locally to exclude duplicate/overlapping runs.
    """
    lamps, ranges = [], []
    scenes = 0
    for capture in captures:
        rows = capture["records"]
        if (capture["phase"] != "done" or not isinstance(rows, list) or len(rows) != 2
                or _ms(capture, "hardware_writes") != 2
                or not all(capture.get(k) is True for k in ("closed", "restored", "same_owner"))):
            raise ValueError("expected restored employee pair")
        end = _ms(capture, "seq")
        count = 0
        for index, row in enumerate(rows):
            if (row["opening"] is not (index == 0) or row.get("card") is not False
                    or _ms(row, "writes") != 1 or row.get("measurement_issue")
                    or not all(row.get(k) is True for k in (
                        "submitted", "approved", "confirmed", "complete", "signed_baseline", "confirmed_pair",
                    ))):
                raise ValueError("unverified power change")
            trace = _field_trace(row, earliest=0)
            if (trace[0][1] or trace[1][1] != _ms(row, "fresh_ms")
                    or not _ms(row, "send") <= _ms(row, "ack") < _ms(row, "observed")):
                raise ValueError("inconsistent live recheck")
            messages = _ms(row, "message_count")
            count += messages
            if row.get("child") is True:
                if (index != 1 or messages not in (2, 3, 5)
                        or row.get("other_properties_unchanged") is not True
                        or _ms(row, "verified_writes") != 1
                        or not _ms(row, "initially_at_goal") + 1 == _ms(row, "at_goal") == _ms(row, "targets")):
                    raise ValueError("unverified scene restoration")
                scenes += 1
            else:
                if (("child" in row and row["child"] is not False) or "targets" in row
                        or messages not in (3, 5) or row.get("asked") is not (messages == 5)):
                    raise ValueError("unknown direct turn")
                lamps.append(_interactive_lamp(row, trace))
        ranges.append((end - count, end))
    ranges.sort()
    if not ranges or ranges[0][0] < 0 or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("missing or overlapping employee turns")

    def describe(values):
        return {"samples": len(values), **_distribution(values), "max": max(values)}

    return {
        "pairs": len(ranges),
        "direct_turns": len(lamps),
        "scene_restores_excluded": scenes,
        "no_initial_read_wait": sum(m["room_read_wait"] == 0 for m in lamps),
        "unmeasured_final_paint": sum("key_to_final_paint" not in m for m in lamps),
        "ms": {k: describe([m[k] for m in lamps if k in m]) for k in sorted(set().union(*lamps))},
    }


def interactive_scenes(captures):
    """Measure an acknowledged scene, a follow-up, and the verified room result separately."""
    pairs = list(captures)
    # This also checks non-overlap, both writes, the matching signed baselines
    # and the independent room comparison. Never treat an already satisfied
    # scene or an ordinary power restore as evidence of an actual scene change.
    interactive_pairs(pairs)
    turns = []
    for pair in pairs:
        row = pair["records"][1]
        if (row.get("child") is not True or _ms(row, "message_count") != 5
                or not all(row.get(k) is True for k in (
                    "owns_ack", "owns_final", "asked", "query_answered", "whole_room_metadata",
                ))):
            raise ValueError("expected verified scene and same-thread question")
        ack, progress, observed, paint = (_ms(row, k) for k in ("ack", "progress_ms", "observed", "paint_ms"))
        frame = _ack_received_ms(row)
        push, = row["push_ms"]
        submitted = _ms(row, "submitted_question_at_ms")
        latency = _ms(row, "answer_visible_ms")
        if (type(frame) is not int or type(push) is not int or not ack <= frame <= progress <= submitted < paint
                or not observed <= push <= paint):
            raise ValueError("inconsistent browser event order")
        sent = _ms(row, "send")
        sample = {
            "key_to_gateway_send": sent,
            "gateway_exchange_ms": ack - sent,
            "ack_to_visible_ms": progress - ack,
            "key_to_visible_ack": progress,
            "question_to_visible_answer": latency,
            "key_to_verified_room": paint,
            "ack_to_changed_read": observed - ack,
            "changed_read_to_push_ms": push - observed,
            "push_to_final_paint_ms": paint - push,
            "changed_read_to_final_paint": paint - observed,
            "pre_write_recheck": _ms(row, "fresh_ms"),
        }
        # Older dashboards did not emit these stages. Do not assume missing
        # latencies were zero, or sum durations that can already overlap.
        timing = row["office_room_timing"]
        for k in ("room_read", "early_join_ms", "scene_catalog", "scene_request_purpose",
                  "scene_purpose_overlap_ms", "scene_name_resolution", "scene_name_model",
                  "scene_name_prepared_ms", "scene_name_overlap_ms"):
            if k in timing:
                sample[k] = _ms(timing, k)
        if "query_count" in row and _ms(row, "query_count") != 1:
            raise ValueError("expected exactly one follow-up")
        for k in ("query_read_ms", "query_model_ms"):
            if k in row:
                sample[k] = _ms(row, k)
        purpose = sample.get("scene_request_purpose")
        if purpose is not None and purpose > progress:
            raise ValueError("invalid purpose timing")
        if "scene_purpose_overlap_ms" in sample:
            overlap = sample["scene_purpose_overlap_ms"]
            if purpose is None or overlap > purpose:
                raise ValueError("invalid purpose overlap")
            sample["scene_purpose_wait_ms"] = purpose - overlap
        if ("scene_name_model" in sample and "scene_name_resolution" in sample
                and sample["scene_name_model"] > sample["scene_name_resolution"]):
            raise ValueError("invalid scene resolution timing")
        if "scene_name_prepared_ms" in sample or "scene_name_overlap_ms" in sample:
            prepared = sample.get("scene_name_prepared_ms")
            hidden = sample.get("scene_name_overlap_ms")
            if ("scene_name_model" in sample or "scene_name_resolution" not in sample
                    or prepared is None or hidden is None or not hidden <= prepared <= progress
                    # Durations are rounded separately to the nearest millisecond.
                    or prepared - hidden > sample["scene_name_resolution"] + 1):
                raise ValueError("invalid prepared scene name timing")
            sample["scene_name_wait_ms"] = prepared - hidden
        turns.append((sample, submitted + latency < paint, progress < 1000 and latency < 1000))

    result = {}
    for key in sorted(set().union(*(s for s, _, _ in turns))):
        values = [s[key] for s, _, _ in turns if key in s]
        result[key] = {"samples": len(values), **_distribution(values), "max": max(values)}
    return {
        "verified_scenes": len(turns),
        "question_visible_before_room_result": sum(first for _, first, _ in turns),
        "ack_and_answer_both_under_one_second": sum(fast for _, _, fast in turns),
        "ms": result,
    }


def employee_milestones(captures):
    """From Enter to visible receipt, first changed gateway read and final visible result.

    Compare verified local pairs only. A gateway observation does not establish
    the time at which a physical fixture moved or illuminated.
    """
    pairs = list(captures)
    interactive_pairs(pairs)
    groups = {"direct": [], "scene": []}
    for pair in pairs:
        traffic = pair["traffic"]
        if (not _ms(traffic, "http") or not _ms(traffic, "ws") or _ms(traffic, "off_host")
                or pair.get("monitor_error") or any(
                    pair[k].get("ssh_local") is not True or _ms(pair[k], "nonlocal_connections")
                    for k in ("before", "after"))):
            raise ValueError("incomplete local connection evidence")
        for row in pair["records"]:
            scene = row.get("child") is True
            events = {"gateway_change": _ms(row, "observed")}
            # Some older scene restores only record the member's receipt. The
            # employee must have seen the parent scene's own update to count it.
            for key in ("owns_ack", "owns_final"):
                if type(row[key]) is not bool:
                    raise ValueError("missing receipt ownership")
            if row["owns_ack"]:
                frame = _ack_received_ms(row)
                visible = _ms(row, "progress_ms")
                if type(frame) is not int or not row["ack"] <= frame <= visible:
                    raise ValueError("inconsistent acknowledgement display")
                events["visible_ack"] = visible
            if row["owns_final"] and row.get("paint_ms") is not None:
                push, = row["push_ms"]
                paint = _ms(row, "paint_ms")
                if (type(push) is not int or not row["observed"] <= push <= paint
                        or paint < events.get("visible_ack", 0)
                        or (scene and row.get("whole_room_metadata") is not True)):
                    raise ValueError("inconsistent final result")
                events["visible_result"] = paint
            groups["scene" if scene else "direct"].append(events)

    return {
        name: {"turns": len(turns), **{
            event: _milestone_stats(turns, event) for event in ("visible_ack", "gateway_change", "visible_result")
        }} for name, turns in groups.items()
    }


def browser_delivery(captures):
    """Separate device completion, server work, the history fetch and display.

    The automation callback can run late. Only a browser protocol timestamp
    paired with the persisted message and history response anchors this report.
    The server's checked mark precedes the append, so this does not claim to
    measure SQLite commit latency alone.
    """
    pairs = list(captures)
    employee_milestones(pairs)
    groups = {"direct": [], "scene": []}
    for pair in pairs:
        for row in pair["records"]:
            paths = row["receipt_network"]
            if (not row["owns_ack"] or not row["owns_final"] or not isinstance(paths, dict)
                    or paths.get("matched") is not True):
                raise ValueError("unmatched dashboard history")
            marks = row["delivery"]
            origin = _ms(marks, "accepted_at_ms")
            if not row["ack"] <= origin <= row["observed"]:
                raise ValueError("unmatched ACK origin")
            phases = ("worker", "session_lock", "thread_lock", "access", "employee", "agent", "history", "checked")
            times = [origin + _ms(marks, key) for key in phases]
            wire = [_ms(paths, k) for k in ("frame", "request", "headers", "loaded")]
            paint = _ms(row, "paint_ms")
            seen = row["observed"]
            timeline = [seen, *times, *wire, paint]
            if timeline != sorted(timeline):
                raise ValueError("out-of-order server or browser receipt")
            worker, _, locked, _, _, agent, history, checked = times
            frame, request, headers, loaded = wire
            group = "scene" if row.get("child") else "direct"
            groups[group].append({
                "read_to_worker": worker - seen, "worker_to_locks": locked - worker,
                "locks_to_agent": agent - locked, "read_history": history - agent,
                "match_receipt": checked - history, "append_and_push": frame - checked,
                "frame_to_request": request - frame, "request_to_headers": headers - request,
                "headers_to_loaded": loaded - headers, "loaded_to_paint": paint - loaded,
                "frame_to_paint": paint - frame, "read_to_paint": paint - seen,
            })
    return {
        key: {"turns": len(rows), "ms": {
            phase: {**_distribution([r[phase] for r in rows]), "max": max(r[phase] for r in rows)}
            for phase in rows[0]
        } if rows else {}} for key, rows in groups.items()
    }


def _milestone_stats(turns, event):
    values = [t[event] for t in turns if event in t]
    return {
        "samples": len(values), "missing": len(turns) - len(values),
        "under_1s": sum(v < 1000 for v in values),
        **({"ms": {**_distribution(values), "max": max(values)}} if values else {}),
    }


def readback_window(captures):
    """Locate the last old reading and the first confirmed new one in each local turn.

    Start times belong to completed reads. An old reply can be a node-only
    probe. The new value needs a full check. The intervening gap may include
    missed probes or other work and does not measure a device transition.
    """
    pairs = list(captures)
    employee_milestones(pairs)
    groups = {"direct": [], "scene": []}
    for pair in pairs:
        for row in pair["records"]:
            polls = row["trace"][3:]
            paths = _read_paths(row, polls)
            if not paths:
                raise ValueError("need the ordered field reads")
            validate_readback_paths(paths)
            ack = row["ack"]
            changed, duration = polls[-1]
            metrics = dict(ack_to_confirmed_read=changed - ack, confirming_read=duration)
            if len(polls) > 1:
                old, cost = polls[-2]
                metrics.update(
                    enter_to_last_old_start=old - cost,
                    ack_to_last_old_start=old - cost - ack,
                    last_old_read=cost,
                    gap_between_reads=changed - duration - old,
                    last_old_start_to_confirmation=changed - old + cost,
                )
            groups["scene" if row.get("child") else "direct"].append(metrics)

    def report(rows):
        with_old = [r for r in rows if "last_old_read" in r]
        return {
            "turns": len(rows),
            "confirmed_on_first_read": len(rows) - len(with_old),
            "old_read_started_at_least_1s_after_enter": sum(r["enter_to_last_old_start"] >= 1000 for r in with_old),
            "old_read_started_at_least_1s_after_ack": sum(r["ack_to_last_old_start"] >= 1000 for r in with_old),
            "ms": {key: _milestone_stats(rows, key) for key in sorted(set().union(*rows))},
        }

    return {name: report(rows) for name, rows in groups.items()}


def read_wait_sensitivity(captures):
    """Estimate how far eliminating each pre-write delay alone could move the UI.

    Hold everything else fixed per turn. Never subtract a whole room read
    that ran alongside inference. A scene's per-member check does not
    describe the whole scene, so include direct lamp operations only.
    """
    pairs = list(captures)
    measured = employee_milestones(pairs)
    estimates = {"no_join_wait": [], "no_recheck_wait": [], "neither_wait": []}
    for pair in pairs:
        for row in pair["records"]:
            if row.get("child") is True:
                continue
            timing = row["office_room_timing"]
            join = timing["early_join_ms"]
            check = row["fresh_ms"]
            if join + check > row["send"]:
                raise ValueError("pre-write waits exceed time to send")
            for name, saving in (("no_join_wait", join), ("no_recheck_wait", check),
                                 ("neither_wait", join + check)):
                events = {
                    "visible_ack": row["progress_ms"] - saving,
                    "gateway_change": row["observed"] - saving,
                }
                if row.get("paint_ms") is not None:
                    events["visible_result"] = row["paint_ms"] - saving
                estimates[name].append(events)

    return {
        "measured": measured["direct"],
        "scene_restores_excluded": measured["scene"]["turns"],
        "sensitivity_only": {
            name: {key: _milestone_stats(group, key)
                   for key in ("visible_ack", "gateway_change", "visible_result")}
            for name, group in estimates.items()
        },
    }


def cache_at_confirmation(captures):
    """Replay a latest-completed power cache alongside independent verified writes.

    Both clocks are from one machine. Age begins at query start. Only samples
    requested after ACK qualify, and neither a later reply nor an equal-tick
    reply can be assumed available. The in-flight one-second checkpoint is
    about the commanded value, not the time when a fixture physically moved.
    """
    checkpoints = {"ack_plus_1s": [], "verified_read": [], "final_paint": []}
    seen = set()
    for pair in captures:
        records, monitor = pair["records"], pair["collection"]
        if (pair["phase"] != "done" or pair["closed"] is not True or pair["restored"] is not True
                or pair["listener_ready"] is not True or _ms(pair, "listener_exit")
                or _ms(pair, "hardware_writes") != 2 or len(records) != 2
                or monitor["complete"] is not True or monitor["closed"] is not False
                or _ms(monitor, "unmatched") or len(monitor["push"]) != 2
                or _network_sample(pair)["browser_off_host"]):
            raise ValueError("expected a complete local on and restore pair")

        samples = monitor["rows"]
        if not isinstance(samples, list) or not samples:
            raise ValueError("missing independent polling stream")
        previous = 0
        for start, end, power, *_ in samples:
            if (type(start) is not int or type(end) is not int or type(power) is not bool
                    or not previous <= start <= end):
                raise ValueError("invalid sample order")
            previous = end

        for index, (row, (push, power)) in enumerate(zip(records, monitor["push"], strict=True)):
            goal = index == 0
            if (row["open"] is not goal or row["submitted"] is not True or row["state_verified"] is not True
                    or row["ordered_stream"] is not True or row["dom"]["failed"] is not False
                    or row.get("no_anchor") or row.get("ui_error") or power is not goal or type(push) is not int):
                raise ValueError("missing verified same-lamp turn")
            enter = _ms(row, "clock")
            ack = enter + _ms(row, "ack")
            verified = enter + _ms(row, "observed")
            paint = enter + _ms(row["dom"], "finalPaint")
            stop = _ms(records[1], "clock") if goal else samples[-1][1] + 1
            _field_trace(row, earliest=0)
            if (enter in seen or not samples[0][0] <= enter <= enter + _ms(row, "send") <= ack < verified <= paint < stop
                    or not ack <= push < stop):
                raise ValueError("ambiguous or repeated turn")
            seen.add(enter)
            polls = [(a, b, p) for a, b, p, *_ in samples if ack < a <= b < stop]
            if not polls or polls[0][2] is goal or polls[-1][2] is not goal or any(
                    one[2] is goal and two[2] is not goal for one, two in zip(polls, polls[1:])):
                raise ValueError("independent stream did not confirm a single transition")

            for key, when in (("ack_plus_1s", ack + 1000), ("verified_read", verified), ("final_paint", paint)):
                # No extrapolation across a second command or beyond the recording.
                if when >= stop or when > samples[-1][1] or any(b == when for _, b, _ in polls):
                    checkpoints[key].append(None)
                    continue
                latest = next(((when - a, p is goal) for a, b, p in reversed(polls) if b < when), None)
                checkpoints[key].append(latest)

    if not seen:
        raise ValueError("missing verified pairs")
    result = {}
    for name, entries in checkpoints.items():
        valid = [item for item in entries if item is not None]
        limits = []
        for limit in (100, 200, 500):
            eligible = [age for age, _ in valid if age <= limit]
            old = [age for age, matches in valid if age <= limit and not matches]
            limits.append(dict(max_age_ms=limit, eligible=len(eligible), previous_value=len(old),
                               youngest_previous_ms=min(old, default=None)))
        result[name] = dict(unavailable=len(entries) - len(valid), thresholds=limits)
    return dict(turns=len(seen), checkpoints=result)


def polling_comparison(captures, study):
    """Cross each direct turn with every independently timed polling opportunity.

    This is an optimistic sensitivity calculation at submission, not a test of
    cached writes. Even an eligible sample can change before the model finishes.
    Do not infer a hit from future agreement with the reference measurement.
    """
    pairs = list(captures)
    verified = interactive_pairs(pairs)
    turns = [(r["progress_ms"], r["office_room_timing"]["early_join_ms"])
             for p in pairs for r in p["records"] if not r.get("child")]
    rows = study["records"]
    if (study.get("complete") is not True or _ms(study, "hardware_writes") or study.get("error")
            or not isinstance(rows, list) or not rows or len(turns) != verified["direct_turns"]):
        raise ValueError("expected completed read-only polling comparison")
    samples = {}
    for row in rows:
        period, slot = _ms(row, "period"), _ms(row, "slot")
        reverse, available = row["iteration"], row["available"]
        phase = _ms(row, "phase")
        group = samples.setdefault(period, {True: {}, False: {}})
        if (period == 0 or phase >= 100 or type(reverse) is not bool or type(available) is not bool
                or slot in group[reverse]):
            raise ValueError("invalid polling slot")
        age = row.get("age")
        if available:
            if (type(age) not in (float, int) or not 0 <= age < float("inf")
                    or any(row.get(k) is not True for k in ("devices", "actuators", "labels"))):
                raise ValueError("missing or inconsistent reference state")
        elif age is not None:
            raise ValueError("missing sample has an age")
        group[reverse][slot] = (phase, age)

    def schedule(group, reverse):
        block = group[reverse]
        if not block or sorted(block) != list(range(len(block))):
            raise ValueError("missing polling offsets")
        return [block[i][0] for i in range(len(block))]

    reference = schedule(next(iter(samples.values())), False)
    if len(reference) != len(set(reference)):
        raise ValueError("duplicate sampling phases")
    by_period = []
    for period, group in sorted(samples.items()):
        if schedule(group, False) != reference or schedule(group, True) != reference[::-1]:
            raise ValueError("mismatched polling schedules")
        ages = [age for block in group.values() for _, age in block.values()]
        scenarios = []
        for limit in (100, 200, 500):
            # Age runs from having *started* the previous read. Never use a
            # missing or stale sample, and charge no benefit for a zero wait.
            hits = sum(age is not None and age <= limit for age in ages)
            helped = hits * sum(wait > 0 for _, wait in turns)
            new_fast = hits * sum(total >= 1000 > total - wait for total, wait in turns)
            scenarios.append(dict(max_age_ms=limit, eligible_samples=hits, faster_pairs=helped,
                                  newly_under_1s_pairs=new_fast))
        by_period.append(dict(period_ms=period, nominal_reads_per_hour=3600000 / period,
                              opportunities=len(ages), missing=ages.count(None), pairs=len(ages) * len(turns),
                              if_full_join_wait_removed=scenarios))
    return dict(direct_turns=len(turns), no_wait=verified["no_initial_read_wait"],
                measured_under_1s=sum(total < 1000 for total, _ in turns), sensitivity_only=by_period)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cache-consistency", action="store_true",
                       help="compare completed background samples to verified lamp updates")
    modes.add_argument("--poll-study", type=Path,
                       help="compare direct waits to a separate read-only forward/reverse polling study")
    modes.add_argument("--read-wait-sensitivity", action="store_true",
                       help="estimate local direct-turn latency without each measured pre-write wait")
    modes.add_argument("--readback-window", action="store_true",
                       help="locate the last unchanged gateway reply and the first confirmed update")
    modes.add_argument("--milestones", action="store_true",
                       help="measure the three Enter-key milestones for local direct and scene operations")
    modes.add_argument("--browser-delivery", action="store_true",
                       help="split verified readback to display using matched CDP and dashboard events")
    modes.add_argument("--scene-pairs", action="store_true",
                       help="compare visible acknowledgements, follow-up answers and verified scene results")
    modes.add_argument("--interactive-pairs", action="store_true",
                       help="compare local employee lamp read waits across direct and scene restores")
    modes.add_argument("--signed-pairs", action="store_true",
                       help="compare verified on/restore turns using signed baselines and owner pushes")
    args = parser.parse_args()
    try:
        report = signed_pairs if args.signed_pairs else summarize
        if args.cache_consistency:
            report = cache_at_confirmation
        elif args.interactive_pairs:
            report = interactive_pairs
        elif args.read_wait_sensitivity:
            report = read_wait_sensitivity
        elif args.readback_window:
            report = readback_window
        elif args.milestones:
            report = employee_milestones
        elif args.browser_delivery:
            report = browser_delivery
        elif args.scene_pairs:
            report = interactive_scenes
        captures = (json.loads(p.read_bytes()) for p in args.captures)
        if args.poll_study is not None:
            result = polling_comparison(captures, json.loads(args.poll_study.read_bytes()))
        else:
            result = report(captures)
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete same-host office timing captures")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
