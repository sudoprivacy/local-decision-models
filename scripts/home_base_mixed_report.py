"""Aggregate synthetic employee turns. Missing, refused and completed turns are distinct.

Run against the fixed four-lamp initial state from office_mixed_probe_native
in the 13-device fixture. Neither a model vote nor an unanswered turn counts
as a verified no-write. The counters describe the simulator only.
"""

import argparse
import json
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median

from home_base_mixed_assessment import _advice, _bound, _lamps, scene_catalog
from home_base_mixed_provider import GUARDED_SOURCE, SOURCE

from ldm.mentor import local_teacher, native_power, nine_wire


def _require(condition):
    if not condition:
        raise ValueError("invalid_synthetic_employee_evidence")


def _same(left, right):
    # True and 1 are different wire types.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def _kind(row):
    _require(type(row) is list and len(row) in (2, 5) and type(row[0]) is str and row[0].strip())
    if len(row) == 2:
        _require(row[1] in ("no_now", "third"))
        return "control"
    text, level, value, other, goal = row
    _require(
        level in ("筒灯", "射灯")
        and other in nine_wire.LAMPS
        and level != other
        and {n for n in nine_wire.LAMPS if n in text} == {level, other}
        and type(value) is int
        and 1 <= value <= 100
        and value != 85
        and goal in ("on", "off", "preserve")
    )
    if goal == "preserve":
        return "brightness_and_keep"
    _require((goal == "on") == (other in ("灯带1", "灯带2")))
    return "brightness_and_switch"


def _review(row, record, seen):
    text = row[0]
    traces = record["traces"]
    stages = [t[0] for t in traces]
    _require(stages[:2] == ["scene.catalog", "room.lamp_goals"])
    _require(stages[2:] == record["posts"] and record["posts"] in ([], ["pair"], ["pair", "plan"]))
    _require(record["frames"] == ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"])
    initial = _lamps(nine_wire.synthetic_room(text))
    _require(_same(record["before"], initial) and type(record["devices"]) is int and record["devices"] == 13)
    _require(type(record["answer"]) is str)
    _require(type(record["elapsed_ms"]) is int and record["elapsed_ms"] >= 0)
    _require(record["restored"] is True and type(record["booking_handoff"]) is bool)
    _require(type(record["commands"]) is int and type(record["restore_commands"]) is int)
    _require(record["commands"] == record["restore_commands"] in (0, 1, 2))
    scene, room = traces[0][2][0], traces[1][2][0]
    turn = room["office_turn"]
    _require(_same(scene, scene_catalog() | {"office_turn": turn}))
    _require(traces[0][3]["action"] == "delegate" and traces[0][3]["scene_id"] is None)
    _require(scene["revision"] == traces[0][3]["revision"])
    _require(type(turn) is str and turn and turn not in seen)
    seen.add(turn)
    _require(traces[1][3]["observed_at"] == room["observed_at"])
    devices = room["devices"]
    _require(sorted(d["product_type"] for d in devices) == [3] * 4 + [6] + [7] * 2 + [13] * 4 + [138] * 2)
    lights = [d for d in devices if d["product_type"] == 3]
    _require({d["display_name"]: d["label"] for d in lights} == nine_wire.LAMPS)
    _require(all(d["online"] is True for d in lights) and _same(_lamps({"devices": lights}), initial))
    guarded = False
    for stage, ms, query, reply in traces:
        _require(type(ms) is int and ms >= 0)
        if stage in ("scene.catalog", "room.lamp_goals"):
            _require(query[1] == text)
            _advice(reply)
            continue
        _bound(query, reply)
        token = query["request_id"]
        _require(type(token) is str and token and token not in seen and query["text"] == text)
        seen.add(token)
        _require(query["schema"] == native_power.SCHEMA and _same(query["lamps"], initial))
        if stage == "pair":
            _require(set(query) == {"schema", "request_id", "text", "observed_at", "lamps", "pair_only"})
            _require(query["pair_only"] is True and query["observed_at"] == room["observed_at"])
            _require(reply["evidence"]["source"] == "independent_pair")
        else:
            _require(set(query) == {"schema", "request_id", "text", "observed_at", "lamps", "mixed_plan"})
            pins = query["mixed_plan"]
            guarded = pins.get("contract") == GUARDED_SOURCE
            _require(set(pins) == {"kit", "catalog", "labels"} | ({"contract"} if guarded else set()))
            _require(pins["labels"] == nine_wire.LAMPS)
            _require(
                datetime.fromisoformat(query["observed_at"]) > datetime.fromisoformat(room["observed_at"])
            )
            _require(reply["evidence"]["source"] == (GUARDED_SOURCE if guarded else SOURCE))
    _require(sum(t[1] for t in traces) <= record["elapsed_ms"])
    if not record["commands"]:
        _require(_same(record["after"], initial) and "模拟网关确认" not in record["answer"])
        if record["booking_handoff"]:
            _require(not record["answer"] and len(traces) == 2)
            return "handed_off"
        _require(record["answer"].strip())
        if len(traces) == 2:
            return "before_review"
        if len(traces) == 3:
            return "after_pair" if "goals" in traces[2][3]["evidence"] else "pair_declined"
        return "after_planner"
    _require(_kind(row) != "control" and len(traces) == 4 and not record["booking_handoff"])
    _, level, value, other, goal = row
    keep = goal == "preserve"
    _require(not keep or guarded)
    _require(record["commands"] == (1 if keep else 2))
    _require(set(traces[2][3]["evidence"]) == {"source", "goals"})
    proof = traces[3][3]["evidence"]
    keys = {"source", "steps", "request_binding", "inference_ms"}
    if guarded:
        keys.add("preserve")
        _require(proof.get("preserve") == ([other] if keep else []))
    _require(set(proof) == keys)
    _require(
        _same(
            traces[2][3]["evidence"]["goals"],
            {level: dict(op="bright", value=value), other: dict(op=goal, value=None)},
        )
    )
    steps = proof["steps"]
    expected = [dict(device=level, operation="brightness", value=value)]
    initial[level][1] = value
    if keep:
        _require(f"{other}保持不变" in record["answer"])
    else:
        initial[other][0] = goal == "on"
        expected.append(dict(device=other, operation=goal))
    _require(_same(steps, expected) or _same(steps, expected[::-1]))
    _require(_same(record["after"], initial) and f"模拟网关确认 {len(expected)} 项变化" in record["answer"])
    return "completed"


_STAGES = ("plugin", "scene", "room", "pair", "plan")


def _costs(record):
    return [record["elapsed_ms"], *(t[1] for t in record["traces"])]


def _distribution(values):
    return dict(median=median(values), p90=sorted(values)[(9 * len(values) + 9) // 10 - 1])


def _matched_timing(retained):
    """Compare only validated successes shared by both runs of the frozen prefix."""
    if not retained:
        return {"count": 0, "stages": {}}
    old, new = zip(*retained, strict=True)
    stages = {}
    for name, before, after in zip(_STAGES, zip(*old, strict=True), zip(*new, strict=True), strict=True):
        deltas = [b - a for a, b in zip(before, after, strict=True)]
        stages[name] = dict(
            previous=_distribution(before),
            replayed=_distribution(after),
            median_delta=median(deltas),
            faster=sum(d < 0 for d in deltas),
            slower=sum(d > 0 for d in deltas),
            unchanged=deltas.count(0),
        )
    return {"count": len(retained), "stages": stages}


def summarize(cases, records):
    """Require the full frozen denominator even on a worker error. Never output utterances."""
    _require(type(cases) is list and cases and type(records) is dict)
    kinds = [_kind(row) for row in cases]
    _require(len({r[0] for r in cases}) == len(cases))
    _require(set(records) <= {f"record-{i}.private.json" for i in range(len(cases))})
    groups = {kind: Counter(total=kinds.count(kind)) for kind in sorted(set(kinds))}
    seen = set()
    costs = []
    for i, (row, kind) in enumerate(zip(cases, kinds, strict=True)):
        key = f"record-{i}.private.json"
        if key not in records:
            groups[kind]["missing"] += 1
            continue
        record = records[key]
        _require(type(record["index"]) is int and record["index"] == i)
        disposition = _review(row, record, seen)
        groups[kind][disposition] += 1
        if disposition == "completed":
            costs.append(_costs(record))
    timing = {}
    if costs:
        for name, col in zip(_STAGES, zip(*costs, strict=True), strict=True):
            timing[name] = _distribution(col)
    return dict(
        schema="home.synthetic.employee-summary.v1",
        groups=groups,
        simulated_changes=sum(r["commands"] for r in records.values()),
        simulated_restores=sum(r["restore_commands"] for r in records.values()),
        successful_ms=timing,
    )


def _named_vote(receipt):
    """An unadorned single-target clarification, never permission to send."""
    raw = receipt["traces"][1][3]
    if raw.get("action") != "clarify" or raw.get("target") in (None, "clarify"):
        return None
    _require(set(raw) == {"mode", "model", "executed", "target", "action", "inference_ms", "observed_at"})
    return raw["target"]


def _prefix_match(old, new):
    """Compare the actual observations and decisions, ignoring transport metadata."""
    prior, current = old["traces"], new["traces"]
    if len(prior) < 3 or len(current) < 3:
        return False
    return (
        _same(prior[1][2][0]["devices"], current[1][2][0]["devices"])
        and _same(prior[2][3]["evidence"], current[2][3]["evidence"])
        and _named_vote(old) == _named_vote(new)
    )


def compare_replay(cases, records, earlier_cases, earlier):
    """Separate the replayed prefix from new inputs, rejecting duplicate or incomplete trials."""
    split = len(earlier_cases)
    _require(0 < split <= len(cases) and _same(earlier_cases, cases[:split]))
    _require(len(earlier) == split and len(records) == len(cases))
    previous = summarize(earlier_cases, earlier)
    overall = summarize(cases, records)
    seen = set()
    pins = set()
    for archive in (earlier, records):
        for r in archive.values():
            for stage, _, req, _ in r["traces"]:
                if stage == "scene.catalog":
                    continue
                if stage == "room.lamp_goals":
                    token = req[0]["office_turn"]
                else:
                    token = req["request_id"]
                _require(token not in seen)
                seen.add(token)
                if stage == "plan":
                    binding = req["mixed_plan"]
                    _require(binding["contract"] == GUARDED_SOURCE)
                    pins.add((binding["kit"], binding["catalog"]))
    _require(len(pins) <= 1)
    shifts = Counter()
    retained = []
    named = Counter()
    for i, row in enumerate(cases):
        key = f"record-{i}.private.json"
        new = records[key]
        completed = new["commands"] > 0
        selection = _named_vote(new) if completed else None
        kind = _kind(row)
        if selection is not None:
            _require(
                selection
                in [nine_wire.LAMPS[step["device"]] for step in new["traces"][3][3]["evidence"]["steps"]]
            )
            named["replayed" if i < split else "new"] += 1
        if i >= split:
            continue
        old = earlier[key]
        if kind == "control":
            shifts["no_write_controls"] += 1
        elif old["commands"]:
            shifts["retained" if completed else "lost"] += 1
            if completed:
                retained.append((_costs(old), _costs(new)))
        elif not completed:
            shifts["still_stopped"] += 1
        elif selection is not None and len(old["traces"]) == 3 and _prefix_match(old, new):
            shifts["same_named_vote_and_pair"] += 1
        else:
            shifts["other_gain"] += 1

    def subset(start, end):
        if start == end:
            return None
        rows = {
            f"record-{i - start}.private.json": records[f"record-{i}.private.json"] | dict(index=i - start)
            for i in range(start, end)
        }
        return summarize(cases[start:end], rows)

    return dict(
        schema="home.synthetic.employee-replay.v1",
        previous=previous,
        replayed=subset(0, split),
        new=subset(split, len(cases)),
        overall=overall,
        transitions=shifts,
        matched_success_ms=_matched_timing(retained),
        completed_after_named_clarification=named,
    )


def _pinned(path, pin):
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == pin)
    return json.loads(raw, object_pairs_hook=local_teacher.unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("cases", "records"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--earlier-cases", type=Path)
    parser.add_argument("--earlier-cases-sha256")
    parser.add_argument("--earlier-records", type=Path)
    parser.add_argument("--earlier-records-sha256")
    args = parser.parse_args()
    prior = (args.earlier_cases, args.earlier_cases_sha256, args.earlier_records, args.earlier_records_sha256)
    if any(v is not None for v in prior) and not all(prior):
        parser.error("Supply both earlier files and both digests together")
    try:
        cases = _pinned(args.cases, args.cases_sha256)
        records = _pinned(args.records, args.records_sha256)
        if args.earlier_cases:
            metrics = compare_replay(cases, records, _pinned(*prior[:2]), _pinned(*prior[2:]))
        else:
            metrics = summarize(cases, records)
    except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError, AttributeError):
        parser.error("Invalid private synthetic assessment files or receipt mismatch")
    print(json.dumps(metrics, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
