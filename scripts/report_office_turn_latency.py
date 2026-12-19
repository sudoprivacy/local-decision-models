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


def _before_send(row, parts):
    """Partition the decision-to-send span of a verified absolute-power turn.

    Field trace pairs are [end relative to Enter, read duration]. The third
    pair is the write acknowledgement with duration zero, not a third read.
    Gaps include other work (e.g. name verification), not just idle time.
    """
    trace = row["trace"]
    if not isinstance(trace, list) or len(trace) < 4:
        raise ValueError("incomplete power trace")
    previous = row["send"] - parts["decision_to_send"]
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
    (first, read1), (second, read2) = trace[:2]
    decision = row["send"] - parts["decision_to_send"]
    return dict(decision_to_first_read=first - read1 - decision, first_read=read1,
                between_reads=second - read2 - first, second_read=read2,
                last_read_to_send=row["send"] - second)


def _after_ack(row):
    """Use only traces already validated by _before_send.

    Gaps include polling intervals, scheduling and logging. Neither they nor
    the last non-final reply establish the physical moment the lamp changed.
    """
    reads = row["trace"][3:]
    spent = sum(duration for _, duration in reads)
    final_end, final_ms = reads[-1]
    prior_end = reads[-2][0] if len(reads) > 1 else row["ack"]
    return dict(read_calls=spent, outside_reads=final_end - row["ack"] - spent,
                gap_before_final=final_end - final_ms - prior_end, final_read=final_ms)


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


def _entry_events(row, source):
    """Split the browser's observed lead-in. Frame taps are not server spans."""
    events = row[source]
    if source == "edge" and not _ms(row, "calibrated"):
        raise ValueError("missing Edge handshake clock")
    if not isinstance(events, dict):
        raise ValueError("invalid socket event timings")
    keys = ("user_turn", "execution.state", "turn.started", "state_snapshot")
    if not all(k in events for k in keys):
        return None
    sent, queued, started, snapshot = (_ms(events, key) for key in keys)
    entry = _ms(row, "entry_ms")
    if not sent <= queued <= started <= snapshot <= entry:
        raise ValueError("out-of-order socket event timings")
    return dict(enter_to_user_frame=sent, user_frame_to_execution=queued - sent,
                execution_to_start=started - queued, start_to_snapshot=snapshot - started,
                snapshot_to_plugin=entry - snapshot)


def _model_calls(metrics):
    """Break down the two timed plugin calls, not network RTT.

    The second inference receipt is cumulative. The device read is concurrent
    with the first vote; only its non-overlapped wait can enter the last field.
    Rounded or mismatched receipts that imply negative durations do not support
    this partition. Never clip a difference or count the catalog vote twice.
    """
    catalog = _ms(metrics, "scene_catalog")
    room = _ms(metrics, "room_model")
    catalog_inference = _ms(metrics, "scene_catalog_inference_ms")
    room_inference = _ms(metrics, "room_model_inference_ms") - catalog_inference
    spans = dict(
        catalog_inference=catalog_inference,
        catalog_other=catalog - catalog_inference,
        room_inference=room_inference,
        room_other=room - room_inference,
        outside_calls=_ms(metrics, "room_read_to_decision_ms") - catalog - room,
    )
    if min(spans.values()) < 0:
        raise ValueError("inconsistent model call intervals")
    return spans


def _optimistic_call_budget(pairs):
    """Subtract each turn's two non-inference spans and optional gateway write RTT.

    Sensitivity calculation only. Even SDK work, queueing, and gateway processing
    inside these intervals are removed. Hold all other stages fixed, including
    the observed state lag. Ignore possible loss of overlap with the room read.
    """
    savings, renders, acks = [], [], []
    for parts, calls in pairs:
        saved = calls["catalog_other"] + calls["room_other"] + parts.get("write_rtt", 0)
        savings.append(saved)
        renders.append(sum(parts.values()) - saved)
        if "write_rtt" in parts:
            acks.append(renders[-1] - parts["ack_to_observation"] - parts["observation_to_render"])
    result = dict(count=len(pairs), removed_median_ms=median(savings),
                  render_median_ms=median(renders), render_under_1s=sum(ms < 1000 for ms in renders))
    if acks:
        result.update(ack_median_ms=median(acks), ack_under_1s=sum(ms < 1000 for ms in acks))
    return result


def _summarize_calls(calls):
    # Calculate a paired residual first; sums of component medians are biased.
    other = [c["catalog_other"] + c["room_other"] for c in calls]
    return {
        "count": len(calls),
        "median_ms": {key: median(c[key] for c in calls) for key in calls[0]},
        "calls_excluding_inference_median_ms": median(other),
        "calls_excluding_inference_max_ms": max(other),
        "calls_excluding_inference_at_least_1s": sum(ms >= 1000 for ms in other),
    }


def _overlap_budget(rows):
    """What if initial work could start at the observed WS snapshot?

    Arithmetic only. Assume the two parallel calls start together and the
    device decision waits for both. Preserve the rest of the captured turn,
    including observed readback lag. The snapshot is a browser marker, not
    evidence of authorization, data freshness or a server-side launch point.
    """
    def scenario(move_read):
        gains, renders, acks = [], [], []
        for lead, read, catalog, end, ack in rows:
            remaining_read = read - lead if move_read else read
            saved = max(read, catalog) - max(0, remaining_read, catalog - lead)
            gains.append(saved)
            renders.append(end - saved)
            if ack is not None:
                acks.append(ack - saved)
        result = dict(saved_median_ms=median(gains), render_median_ms=median(renders),
                      render_under_1s=sum(t < 1000 for t in renders))
        if acks:
            result.update(ack_median_ms=median(acks), ack_under_1s=sum(t < 1000 for t in acks))
        return result

    return dict(count=len(rows), catalog_only=scenario(False), catalog_and_read=scenario(True))


def _entry_stats(frames):
    return {
        "count": len(frames),
        "total_ms": sum(sum(entry.values()) for entry in frames),
        "median_ms": {key: median(entry[key] for entry in frames) for key in frames[0]},
    }


def _subsecond_budget(rows, totals):
    """Paired arithmetic for the <1 s target, keeping all non-inference time fixed.

    Negative headroom means the other work alone was already too slow.
    This is a diagnostic bound, not a prediction of a faster model's latency.
    """
    headroom = [999 - (total - row["model"]) for row, total in zip(rows, totals, strict=True)]
    return {
        "count": len(rows),
        "minimum_saving_median_ms": median(max(0, total - 999) for total in totals),
        "model_headroom_median_ms": median(headroom),
        "outside_model_at_least_1s": sum(limit < 0 for limit in headroom),
    }


def _query_positions(groups):
    """Compare the first recorded query with later queries, without inferring cache state."""
    result = {}
    for name, rows in groups.items():
        if not rows:
            continue
        totals = [sum(row.values()) for row in rows]
        result[name] = {
            "count": len(rows),
            "enter_to_render_median_ms": median(totals),
            "to_plugin_median_ms": median(row["to_plugin"] for row in rows),
            "model_median_ms": median(row["model"] for row in rows),
            "outside_model_median_ms": median(
                total - row["model"] for total, row in zip(totals, rows, strict=True)
            ),
            "render_under_1s": sum(total < 1000 for total in totals),
        }
    return result


def _workflow_entry(row, events, steps):
    """Join same-host stamps by exact user/context offsets, never a nearest timestamp.

    The history export uses plugin entry as zero. Edge uses Enter as zero.
    These spans include scheduler time and do not time individual functions.
    """
    end = _ms(row, "entry_ms")
    if not isinstance(events, list) or not isinstance(steps, list) or len(events) < 2:
        raise ValueError("missing workflow stamps")
    last = 0
    for name, offset in events + steps:
        if not isinstance(name, str) or type(offset) is not int or not last <= end + offset <= end:
            raise ValueError("invalid workflow order")
        last = end + offset
    if events[0][0] != "user" or any(name != "context" for name, _ in events[1:]):
        raise ValueError("unexpected trajectory")
    expected = [[name, end + offset] for name, offset in events]
    anchors = row["checkpoints"]
    if anchors != expected or any(type(ms) is not int for _, ms in anchors):
        raise ValueError("workflow and browser captures do not match")
    markers = ("input", "SkillsMiddleware.before_agent", "MemoryMiddleware.before_agent",
               "HarnessMemoryMiddleware.before_model", "model")
    selected = [(name, end + offset) for name, offset in steps if name in markers]
    if tuple(name for name, _ in selected) != markers:
        raise ValueError("missing, repeated or reordered workflow checkpoints")
    times = [0, expected[0][1], expected[-1][1], *(ms for _, ms in selected), end]
    labels = ("enter_to_user", "user_to_last_context", "last_context_to_input", "input_to_skills",
              "skills_to_memory", "memory_to_before_model", "before_model_to_model", "model_to_plugin")
    return {label: b - a for label, a, b in zip(labels, times[:-1], times[1:], strict=True)}


def _workflow_stats(history, turns):
    """Require one contiguous employee thread window, including intervening writes."""
    if history["unchanged"] is not True or _ms(history, "hardware_writes") != 0:
        raise ValueError("expected stable read-only workflow export")
    records = history["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("empty workflow export")
    first = _ms(history, "seq") - 2 * (len(records) - 1)
    groups = {"first": [], "subsequent": []}
    for index, ((seq, events, steps), (position, row)) in enumerate(zip(records, turns, strict=True)):
        if type(seq) is not int or seq <= 0 or seq != first + 2 * index:
            raise ValueError("non-contiguous workflow export")
        # The original power captures have no independent trajectory offsets.
        # Keep their position in the window without assigning them any spans.
        if position is not None:
            groups[position].append(_workflow_entry(row, events, steps))
    if not groups["first"]:
        raise ValueError("no query captures to align")
    return {name: {**_entry_stats(rows), "max_ms": {k: max(r[k] for r in rows) for k in rows[0]}}
            for name, rows in groups.items() if rows}


def summarize(captures, *, workflow=None):
    turns = []
    buckets = {"query": [], "lamp_power": []}
    query_positions = {"first": [], "subsequent": []}
    browser_positions = {pos: [] for pos in query_positions}
    progress = {key: [] for key in buckets}
    read_progress = {key: [] for key in buckets}
    ack_paint = []
    ack_render_lags = []
    model_calls = {key: [] for key in buckets}
    initial_calls = {key: [] for key in buckets}
    # Playwright can report queued CDP events tens of milliseconds after
    # the browser's own timestamp. Never pool those clocks across captures.
    entry_events = {key: {"ws": [], "edge": []} for key in buckets}
    sent_offsets = {key: [] for key in buckets}
    before_send = []
    after_ack = []
    read_counts = []
    prior_replies = []
    overlap = {key: [] for key in buckets}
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
        for index, row in enumerate(records):
            parts = segments(row, power=bool(writes))
            buckets[name].append(parts)
            if not writes:
                position = "first" if index == 0 else "subsequent"
                query_positions[position].append(parts)
            if workflow is not None:
                turns.append((None if writes else position, row))
            incoming = {}
            snapshot_lead = None
            for source in ("ws", "edge"):
                if source in row:
                    entry = _entry_events(row, source)
                    if entry is not None:
                        entry_events[name][source].append(entry)
                        if source == "ws":
                            snapshot_lead = entry["snapshot_to_plugin"] + parts["plugin_setup"]
                        if not writes and source == "edge":
                            browser_positions[position].append(entry)
                        incoming[source] = entry["enter_to_user_frame"]
            if len(incoming) == 2:
                sent_offsets[name].append(incoming["ws"] - incoming["edge"])
            # Compare individual wall durations. These are overlapping calls,
            # not extra stages, and their launch timestamps may differ.
            metrics = row["metrics"]
            if "scene_catalog" in metrics and "room_model" in metrics:
                model_calls[name].append((parts, _model_calls(metrics)))
            if all(k in metrics for k in ("room_read", "scene_catalog")):
                read, catalog = _ms(metrics, "room_read"), _ms(metrics, "scene_catalog")
                initial_calls[name].append((read, catalog))
                if snapshot_lead is not None:
                    if max(read, catalog) > metrics["room_read_to_decision_ms"]:
                        raise ValueError("call outside decision window")
                    overlap[name].append((snapshot_lead, read, catalog, sum(parts.values()), row.get("ack")))
            if writes and "trace" in row:
                before_send.append(_before_send(row, parts))
                after_ack.append(_after_ack(row))
                read_counts.append(len(row["trace"]) - 3)
                if read_counts[-1] > 1:
                    prior_replies.append(row["trace"][-2][0] - row["ack"])
            dom = row["dom"]
            if dom.get("painted") is not None:
                first = _ms(dom, "painted")
                if not row["entry_ms"] <= first <= dom["finalPaint"]:
                    raise ValueError("out-of-order progress")
                progress[name].append(first)
                if "room_read" in metrics and "scene_catalog" in metrics:
                    # Both calls start no earlier than this marker. A paint
                    # faster than the catalog duration is evidence of overlap.
                    # A later paint cannot tell us which operation blocked.
                    start = parts["to_plugin"] + parts["plugin_setup"]
                    delta = first - start
                    if delta < 0:
                        raise ValueError("progress before room handling")
                    read_progress[name].append((delta, metrics["scene_catalog"]))
            if writes and dom.get("ackPaint") is not None:
                displayed = _ms(dom, "ackPaint")
                if not row["ack"] <= displayed <= dom["finalPaint"]:
                    raise ValueError("out-of-order acknowledgement")
                ack_paint.append(displayed)
                ack_render_lags.append(displayed - row["ack"])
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
        # Weight the partition by observed elapsed time. Stage medians (and
        # the mean of per-turn percentages) do not partition the total wait.
        elapsed = sum(totals)
        stage_totals = {key: sum(row[key] for row in rows) for key in rows[0]}
        summary = {
            "elapsed_total_ms": elapsed,
            "stage_total_ms": stage_totals,
            "stage_share_percent": (
                {key: round(100 * ms / elapsed, 2) for key, ms in stage_totals.items()} if elapsed else None
            ),
            "stage_at_least_1s": {key: sum(row[key] >= 1000 for row in rows) for key in rows[0]},
            "count": len(rows),
            "median_ms": {k: median(row[k] for row in rows) for k in rows[0]},
            "enter_to_render_median_ms": median(totals),
            "outside_model_median_ms": median(total - row["model"] for total, row in zip(totals, rows, strict=True)),
            "render_under_1s": sum(t < 1000 for t in totals),
            "render_budget": _subsecond_budget(rows, totals),
            "progress_count": len(progress[name]),
            "progress_under_1s": sum(t < 1000 for t in progress[name]),
            "enter_to_progress_median_ms": median(progress[name]) if progress[name] else None,
        }
        if name == "query":
            summary["by_capture_position"] = _query_positions(query_positions)
            summary["render_budget_by_position"] = {
                pos: _subsecond_budget(group, [sum(row.values()) for row in group])
                for pos, group in query_positions.items() if group
            }
        for source, key in (("ws", "entry_events"), ("edge", "browser_entry_events")):
            frames = entry_events[name][source]
            if not frames:
                continue
            summary[key] = _entry_stats(frames)
            if name == "query" and source == "edge":
                summary[key]["by_capture_position"] = {
                    pos: _entry_stats(group) for pos, group in browser_positions.items() if group
                }
        if offsets := sent_offsets[name]:
            summary["send_callback_lag"] = {"pairs": len(offsets), "median_ms": median(offsets)}
        if observed := read_progress[name]:
            summary["read_progress"] = {
                "count": len(observed),
                "room_start_to_paint_median_ms": median(dt for dt, _ in observed),
                "paint_before_catalog_lower_bound": sum(dt < catalog for dt, catalog in observed),
            }
        if model_calls[name]:
            summary["model_calls"] = _summarize_calls([calls for _, calls in model_calls[name]])
            summary["optimistic_call_budget"] = _optimistic_call_budget(model_calls[name])
        if initial_calls[name]:
            reads, catalogs = zip(*initial_calls[name], strict=True)
            summary["initial_calls"] = {
                "count": len(reads),
                "room_read_median_ms": median(reads),
                "scene_catalog_median_ms": median(catalogs),
                "room_read_longer": sum(r > c for r, c in initial_calls[name]),
                "room_read_equal": sum(r == c for r, c in initial_calls[name]),
            }
        if overlap[name]:
            summary["hypothetical_snapshot_overlap"] = _overlap_budget(overlap[name])
        if name == "lamp_power":
            acks = [t - row["ack_to_observation"] - row["observation_to_render"]
                    for row, t in zip(rows, totals, strict=True)]
            summary.update(enter_to_ack_median_ms=median(acks), ack_under_1s=sum(t < 1000 for t in acks))
            summary["ack_budget"] = _subsecond_budget(rows, acks)
            summary.update(ack_progress_count=len(ack_paint),
                           ack_to_progress_median_ms=median(ack_render_lags) if ack_render_lags else None,
                           enter_to_ack_progress_median_ms=median(ack_paint) if ack_paint else None)
            if before_send:
                summary["before_send"] = {
                    "count": len(before_send),
                    "median_ms": {k: median(part[k] for part in before_send) for k in before_send[0]},
                }
                summary["after_ack"] = {
                    "count": len(after_ack),
                    "reads": sum(read_counts),
                    "median_reads": median(read_counts),
                    "first_read_matched": read_counts.count(1),
                    "prior_reply_at_or_after_1s": sum(v >= 1000 for v in prior_replies),
                    "last_prior_reply_median_ms": median(prior_replies) if prior_replies else None,
                    "median_ms": {k: median(part[k] for part in after_ack) for k in after_ack[0]},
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
    if workflow is not None:
        breakdown = _workflow_stats(workflow, turns)
        result["query"]["workflow_by_position"] = breakdown
    if networks:
        result["network"] = {
            "browser_captures": len(networks),
            **{k: (max if k == "max_gap_ms" else sum)(n[k] for n in networks) for k in networks[0]},
        }
    if not result:
        raise ValueError("no captures")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--workflow", type=Path,
                        help="read-only checkpoint export for these captures in chronological order")
    args = parser.parse_args()
    try:
        workflow = json.loads(args.workflow.read_bytes()) if args.workflow else None
        if args.workflow and not isinstance(workflow, dict):
            raise ValueError("invalid workflow export")
        result = summarize((json.loads(p.read_bytes()) for p in args.captures), workflow=workflow)
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        parser.error("expected complete same-host office timing captures")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
