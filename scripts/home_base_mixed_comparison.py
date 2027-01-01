"""Audit shadow planning against employee receipts without exposing raw messages."""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

import home_base_mixed_provider as provider
import home_base_mixed_report as employee
from home_base_mixed_assessment import _bound, _lamps
from home_base_mixed_report import _require, _same

from ldm.mentor import native_power, nine_wire


def _check_call(call, text, seen, expected, total):
    request, reply = call["request"], call["reply"]
    start, end = call["start_ns"], call["end_ns"]
    _require(type(start) is type(end) is int and 0 <= start < end <= total)
    ref = request["request_id"]
    _require(type(ref) is str and len(ref) == 32 and set(ref) <= set("0123456789abcdef") and ref not in seen)
    seen.add(ref)
    stamp = request["observed_at"]
    _require(datetime.fromisoformat(stamp).tzinfo is not None)
    _require(
        _same(
            request,
            dict(
                schema=native_power.SCHEMA,
                text=text,
                lamps=_lamps(nine_wire.synthetic_room(text)),
                observed_at=stamp,
                request_id=ref,
                **expected,
            ),
        )
    )
    _bound(request, reply)
    _require(
        set(reply)
        == {"schema", "request_id", "observed_at", "binding", "executed", "review", "evidence", "elapsed_ms"}
    )
    _require(type(reply["elapsed_ms"]) is int and reply["elapsed_ms"] >= 0)
    return reply["evidence"]


def _pair(proof, names):
    _require(proof["source"] == "independent_pair")
    if set(proof) == {"source", "reason"}:
        _require(proof["reason"] in ("location", "not_immediate", "scope", "order", "incomplete"))
        return None
    _require(set(proof) == {"source", "goals"} and set(proof["goals"]) == names)
    for goal in proof["goals"].values():
        _require(set(goal) == {"op", "value"})
        op, value = goal["op"], goal["value"]
        _require(
            (op == "bright" and type(value) is int and 1 <= value <= 100)
            or (op in ("on", "off", "preserve") and value is None)
        )
    return proof["goals"]


def inspect(item, text, *, kit, catalog, source, seen):
    """Return only unprivileged model proposals, not a permission to act."""
    _require(item["schema"] == "home.synthetic.parallel-review.v1" and item["executed"] is False)
    total = item["elapsed_ns"]
    _require(type(total) is int and total > 0)
    packet, answer = item["worker"]["packet"], item["worker"]["answer"]
    doc, plan = provider.office.session_advice(packet, answer, text, source, catalog, kit, **provider.FLAGS)
    _require(packet["id"] not in seen)
    seen.add(packet["id"])
    one, two = item["plan"], item["pair"]
    pins = dict(kit=kit, catalog=catalog, labels=nine_wire.LAMPS, contract=provider.GUARDED_SOURCE)
    proof = _check_call(one, text, seen, dict(mixed_plan=pins), total)
    _require(_same(proof, provider.project(doc, text, plan, answer["scope_batches"], guarded=True)))
    names = {n for n in nine_wire.LAMPS if n in text}
    _require((len(names) == 2) == (two is not None))
    review = None
    overlap = 0
    if two is not None:
        review = _pair(_check_call(two, text, seen, dict(pair_only=True), total), names)
        _require(one["request"]["observed_at"] == two["request"]["observed_at"])
        overlap = max(0, min(one["end_ns"], two["end_ns"]) - max(one["start_ns"], two["start_ns"]))
    eligible = None
    if "steps" in proof:
        eligible = {
            s["device"]: dict(
                op="bright" if s["operation"] == "brightness" else s["operation"], value=s.get("value")
            )
            for s in proof["steps"]
        }
        eligible.update({k: dict(op="preserve", value=None) for k in proof["preserve"]})
        _require(len(eligible) == 2 and set(eligible) == names)
    return dict(
        raw=plan,
        eligible=eligible,
        review=review,
        agree=eligible is not None and _same(eligible, review),
        overlap_ns=overlap,
    )


def _right(row, plan):
    _, level, amount, other, op = row
    steps = [dict(device=level, operation="brightness", value=amount)]
    if op != "preserve":
        steps.append(dict(device=other, operation=op))
    return (
        plan["route"] == "write"
        and plan["preserve"] == ([other] if op == "preserve" else [])
        and (_same(plan["steps"], steps) or _same(plan["steps"], steps[::-1]))
    )


def _latency(values):
    if not values:
        return dict(count=0)
    return dict(
        count=len(values),
        median=round(median(values), 2),
        p90=round(sorted(values)[(9 * len(values) + 9) // 10 - 1], 2),
    )


def compare(cases, records, *, source, kit, catalog):
    """Evaluate a frozen set of clause swaps, including every refusal and non-action."""
    original = employee.summarize(cases, records)
    _require(len(cases) == len(records))
    seen = set()
    outcomes = {}
    counts = {}
    elapsed, common, shared = [], [], []
    for i, row in enumerate(cases):
        record = records[f"record-{i}.private.json"]
        _require(record["parallel_first"] is (i % 4 in (0, 3)))
        for trace in record["traces"][2:]:
            _require(trace[2]["request_id"] not in seen)
            seen.add(trace[2]["request_id"])
        item = record["parallel"]
        status = inspect(item, row[0], kit=kit, catalog=catalog, source=source, seen=seen)
        kind = employee._kind(row)
        c = counts.setdefault(kind, Counter())
        c["total"] += 1
        for key, ok in (
            ("proposed_write", status["raw"]["route"] == "write"),
            ("eligible_shape", status["eligible"] is not None),
            ("agreement", status["agree"]),
        ):
            c[key] += int(ok)
        if item["pair"] is not None:
            elapsed.append(item["elapsed_ns"] / 1e6)
            c["overlapped"] += int(status["overlap_ns"] > 0)
        if kind == "control":
            continue
        right = _right(row, status["raw"])
        both = status["agree"] and right
        done = record["commands"] > 0
        c["plan_exact"] += int(right)
        c["agreement_exact"] += int(both)
        c["agreement_wrong"] += int(status["agree"] and not right)
        c["only_employee"] += int(done and not both)
        c["only_shadow"] += int(both and not done)
        if done and both:
            common.append(item["elapsed_ns"] / 1e6)
            shared.append(sum(t[1] for t in record["traces"][2:]))
        outcomes[row[0]] = (row[1:], right, both, done)
    for text, (goals, *results) in outcomes.items():
        clauses = text.split("，")
        _require(len(clauses) == 2 and clauses[0] != clauses[1])
        other = "，".join(clauses[::-1])
        _require(other in outcomes and outcomes[other][0] == goals)
        if text < other:
            c = counts[employee._kind([text, *goals])]
            c["pairs"] += 1
            for stage, one, two in zip(
                ("plan", "agreement", "employee"), results, outcomes[other][1:], strict=True
            ):
                c[stage + "_both_orders"] += int(one and two)
                c[stage + "_one_order"] += int(one != two)
    return dict(
        schema="home.synthetic.parallel-report.v1",
        employee=original,
        comparison=counts,
        parallel_ms=_latency(elapsed),
        shared_parallel_ms=_latency(common),
        shared_serial_reviews_ms=_latency(shared),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("cases", "records", "catalog"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--kit-sha256", required=True)
    args = parser.parse_args()
    try:
        result = compare(
            employee._pinned(args.cases, args.cases_sha256),
            employee._pinned(args.records, args.records_sha256),
            source=args.catalog,
            kit=args.kit_sha256,
            catalog=args.catalog_sha256,
        )
        output = json.dumps(result, sort_keys=True, allow_nan=False)
    except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError, AttributeError):
        parser.error("Incomplete comparison or invalid private receipts")
    print(output)


if __name__ == "__main__":
    main()
