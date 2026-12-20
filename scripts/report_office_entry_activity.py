"""Correlate same-host employee query checkpoints, process counters and optional GC observations.

The totals describe the web process, not a single request thread. Counter spans
use only samples wholly inside the measured interval. CPU times are quantized
by Windows. A quiet interval means no change in file/network read and write
operation counts. It does not imply that the process or the CPU was idle.
"""

import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .report_office_query_overlap import summarize as query_summary
    from .report_office_turn_latency import _ms, _workflow_entry
else:
    from report_office_query_overlap import summarize as query_summary
    from report_office_turn_latency import _ms, _workflow_entry


def _validate_points(points):
    """Each point contains two clock fields, two CPU times, cycles and six IO counters."""
    if not isinstance(points, list) or not points:
        raise ValueError("no process coverage")
    for i, p in enumerate(points):
        if (not isinstance(p, list) or len(p) != 11 or any(type(n) is not int for n in p)
                or min(p[1:]) < 0):
            raise ValueError("invalid process counters")
        if i:
            prev = points[i - 1]
            if (p[0] <= prev[0] + prev[1]
                    or any(b < a for a, b in zip(prev[2:], p[2:], strict=True))):
                raise ValueError("inconsistent process counters")
    return max(q[0] + q[1] - p[0] for p, q in zip(points, points[1:])) if len(points) > 1 else 0


def _counters(points, start, end, *, gap=None):
    if gap is None:
        gap = _validate_points(points)
    if points[0][0] + points[0][1] > start or points[-1][0] < end:
        raise ValueError("uncovered interval")
    inner = [p for p in points if start <= p[0] and p[0] + p[1] <= end]
    out = dict(gap_ms=gap, covered_ms=0, flat_ms=0)
    if len(inner) < 2:
        return out
    first, last = inner[0], inner[-1]
    out["covered_ms"] = last[0] - first[0] - first[1]
    out["cpu_ms"] = (last[2] + last[3] - first[2] - first[3]) / 10000
    out["read_kib"] = (last[8] - first[8]) / 1024
    begin = first
    for point in inner[1:]:
        if point[5:7] != begin[5:7]:
            begin = point
        span = point[0] - begin[0] - begin[1]
        if span > out["flat_ms"]:
            out["flat_ms"] = span
            out["flat_cpu_ms"] = (point[2] + point[3] - begin[2] - begin[3]) / 10000
            out["flat_mcycles"] = (point[4] - begin[4]) / 1e6
    return out


def _pause(metrics, entry, start, end):
    """Only the largest completed collection in the three seconds before entry is observed."""
    keys = ("collection_longest_ms", "collection_end_before_entry_ms", "collection_generation")
    if "collection_count_3s" not in metrics and not any(k in metrics for k in keys):
        return {}
    count = _ms(metrics, "collection_count_3s")
    if not count:
        if any(k in metrics for k in keys):
            raise ValueError("unexpected GC timing")
        return dict(gc_overlap_ms=0)
    duration, age, gen = (_ms(metrics, k) for k in keys)
    if gen > 2 or age > 3000 or count > 256:
        raise ValueError("invalid collection window")
    stop = entry - age
    overlap = max(0, min(stop, end) - max(stop - duration, start))
    result = dict(gc_overlap_ms=overlap)
    if overlap:
        result.update(gc_duration_ms=duration, gc_generation=gen)
    return result


def _deferred(rows):
    """Only count the first sighting of each completed idle collection.

    If a counter jumped before the next entry the older pauses are unknown.
    An idle timer is not proof of an idle interval: check against actual Enter.
    """
    latest = None
    previous_cost = None
    costs, margins = [], []
    skipped = monitored = 0
    for row in rows:
        m = row["metrics"]
        keys = ("idle_collection_ms", "idle_end_before_entry_ms")
        if "idle_collections" not in m:
            if any(k in m for k in keys):
                raise ValueError("orphaned idle sample")
            continue
        monitored += 1
        n = _ms(m, "idle_collections")
        if latest is not None and n < latest:
            raise ValueError("counter reset")
        if not n:
            if any(k in m for k in keys):
                raise ValueError("idle timings with no collections")
        else:
            cost, age = (_ms(m, k) for k in keys)
            if n != latest:
                if latest is not None:
                    skipped += n - latest - 1
                previous_cost = cost
                costs.append(cost)
                margins.append(age - _ms(row, "entry_ms"))
            elif cost != previous_cost:
                raise ValueError("inconsistent collection duration")
        latest = n
    group = dict(observed_turns=monitored, distinct_completions=len(costs), skipped_between_samples=skipped,
                 ended_before_enter=sum(margin > 0 for margin in margins),
                 ended_at_or_after_enter=sum(margin <= 0 for margin in margins))
    if costs:
        group.update(duration_median_ms=median(costs), duration_max_ms=max(costs),
                     min_end_to_enter_ms=min(margins))
    return group


def _checkpoint_activity(row, events, steps):
    """Compare intervals on one host. Keep the measured CPU and I/O on the same turn."""
    spans = _workflow_entry(row, events, steps)
    entry = row["entry_ms"]
    points = row["activity"]
    gap = _validate_points(points)
    start = 0
    items = {}
    for label, duration in spans.items():
        end = start + duration
        # Some older probes only cover the input interval. Always validate
        # those counters and never extrapolate past the last measured point.
        item = {}
        if label == "last_context_to_input" or (
                points[0][0] + points[0][1] <= start and points[-1][0] >= end):
            item = _counters(points, start, end, gap=gap)
        item.update(_pause(row["metrics"], entry, start, end))
        item.update(duration_ms=duration, entry_ms=entry)
        items[label] = item
        start = end
    return items


def _entry_memory(row):
    """Bracket Enter and plugin entry with readings of the same web process.

    The Windows counter includes soft faults. It cannot measure disk waits.
    Page counts may fall as the system trims the working set.
    """
    points = row["memory"]
    if not isinstance(points, list) or not points:
        raise ValueError("missing memory readings")
    costs = {p[0]: p[1] for p in row["activity"]}
    previous = None
    for p in points:
        if (not isinstance(p, list) or len(p) != 6 or any(type(n) is not int for n in p)
                or min(p[1:]) < 0 or p[5] > 100 or p[0] not in costs
                or (previous and (p[0] <= previous[0] or p[1] < previous[1]))):
            raise ValueError("invalid memory reading")
        previous = p
    start = next((p for p in reversed(points) if p[0] + costs[p[0]] <= 0), None)
    entry = _ms(row, "entry_ms")
    end = next((p for p in points if p[0] >= entry), None)
    if start is None or end is None:
        raise ValueError("memory counter did not bracket entry")
    return dict(entry_ms=entry, bracket_extra_ms=-start[0] + end[0] + costs[end[0]] - entry,
                page_faults=end[1] - start[1], initial_working_set_kib=start[2],
                working_set_delta_kib=end[2] - start[2], private_delta_kib=end[3] - start[3],
                available_mib=start[4], memory_load_percent=start[5])


def _memory_groups(captures):
    groups = {}
    for batch in captures:
        for index, row in enumerate(batch["records"]):
            if "memory" not in row:
                continue
            item = _entry_memory(row)
            # The legacy field name describes Enter-to-Enter separation.
            # It includes the preceding response, not just idle time.
            key = "first_in_browser"
            if index:
                key = "after_120s" if _ms(row, "prior_idle_ms") >= 120_000 else "follow_up"
            elif row.get("prior_idle_ms") is not None:
                raise ValueError("unexpected initial gap")
            groups.setdefault(key, []).append(item)
    return {name: dict(count=len(rows), max_bracket_extra_ms=max(r["bracket_extra_ms"] for r in rows),
                       medians={k: median(r[k] for r in rows) for k in rows[0]})
            for name, rows in groups.items()}


def summarize(captures, workflow):
    captures = list(captures)
    query_summary(captures, workflow=workflow)
    intervals = []
    rows = (row for cap in captures for row in cap["records"])
    if any(cap.get("counter_error") for cap in captures):
        raise ValueError("incomplete process capture")
    for row, (_, events, steps) in zip(rows, workflow["records"], strict=True):
        intervals.append(_checkpoint_activity(row, events, steps))
    stages = {}
    for name in intervals[0]:
        rows_for_stage = [turn[name] for turn in intervals]
        peak = max(rows_for_stage, key=lambda item: item["duration_ms"])
        stages[name] = dict(median_ms=median(item["duration_ms"] for item in rows_for_stage),
                            longest={k: round(v, 2) for k, v in peak.items()})
    items = []
    for turn in intervals:
        item = turn["last_context_to_input"].copy()
        item["input_ms"] = item.pop("duration_ms")
        items.append(item)
    longest = max(items, key=lambda item: item["input_ms"])
    summary = dict(count=len(items), stages=stages, median_input_ms=median(v["input_ms"] for v in items),
                   max_measurement_gap_ms=max(v["gap_ms"] for v in items),
                   deferred=_deferred(row for cap in captures for row in cap['records']),
                   monitored_turns=sum("gc_overlap_ms" in v for v in items),
                   longest_input_interval={k: round(v, 2) for k, v in longest.items()})
    memory = _memory_groups(captures)
    if memory:
        summary["entry_memory"] = memory
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--workflow", type=Path, required=True)
    args = parser.parse_args()
    try:
        captures = [json.loads(p.read_bytes()) for p in args.captures]
        data = summarize(captures, json.loads(args.workflow.read_bytes()))
    except (OSError, AttributeError, KeyError, ValueError, TypeError, IndexError):
        parser.error("expected complete same-host process and checkpoint exports")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
