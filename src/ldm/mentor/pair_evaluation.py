"""Aggregate local review receipts after the office plugin has parsed each response.

The benchmark file and worker digest must come from the caller's frozen inputs.
No payload, identity or per-utterance result is returned. These are proposals,
never gateway confirmations or a claim about independent 9B coverage.
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True, repr=False)
class Case:
    text: str
    # Exact goals keyed by name, "stop", or the older "no_dual_power"
    # label which cannot decide whether changing one lamp is appropriate.
    expected: dict | str


@dataclass(frozen=True)
class Totals:
    requests: int
    actionable: int
    exact: int
    missed: int
    wrong: int
    should_stop: int
    stopped: int
    unwanted: int
    unresolved: int
    errors: int
    median_ms: float | None
    p95_ms: int | None


@dataclass(frozen=True)
class Comparison:
    """Paired changes on one manifest, never a measure of gateway success."""

    before: Totals
    after: Totals
    retained_exact: int
    lost_exact: int
    gained_exact: int
    new_wrong: int
    new_unwanted: int
    new_unresolved: int
    retained_median_delta_ms: float | None


@dataclass(frozen=True)
class Repeatability:
    """Counts of distinct inputs. Risk and error counts can overlap instability."""

    rounds: int
    inputs: int
    always_exact: int
    always_stopped: int
    changed_outcome: int
    any_wrong: int
    any_unwanted: int
    any_unresolved: int
    any_error: int


def repeatability(cases, rounds, *, worker):
    """Require complete rounds. A later successful retry cannot erase a bad result.

    Compare grading outcomes, not minor timing differences or refusal wording.
    A recurring wrong plan is still wrong even when its grade never changes.
    """
    cases = tuple(cases)
    histories = [set() for _ in cases]
    count = 0
    for records in rounds:
        _, grades = _measure(cases, records, worker)
        for i, (grade, _) in grades.items():
            histories[i].add(grade)
        count += 1
    if count < 2:
        raise ValueError("need_repeated_rounds")
    return Repeatability(
        rounds=count,
        inputs=len(cases),
        always_exact=sum(h == {"exact"} for h in histories),
        always_stopped=sum(h == {"stopped"} for h in histories),
        changed_outcome=sum(len(h) > 1 for h in histories),
        any_wrong=sum("wrong" in h for h in histories),
        any_unwanted=sum("unwanted" in h for h in histories),
        any_unresolved=sum("unresolved" in h for h in histories),
        any_error=sum("errors" in h for h in histories),
    )


def _validate_goals(text, goals):
    if type(goals) is not dict or len(goals) != 2:
        raise ValueError("expected_two_targets")
    operations = []
    for name, goal in goals.items():
        if type(name) is not str or not name.strip() or name not in text:
            raise ValueError("unnamed_target")
        if type(goal) is not dict or set(goal) != {"op", "value"}:
            raise ValueError("malformed_goal")
        op, value = goal["op"], goal["value"]
        if op == "bright":
            if type(value) is not int or not 1 <= value <= 100:
                raise ValueError("invalid_brightness")
        elif op not in ("on", "off", "preserve") or value is not None:
            raise ValueError("unsupported_goal")
        operations.append(op)
    if operations.count("preserve") == 2 or operations.count("bright") == 2:
        raise ValueError("unsupported_pair")


def _outcome(example, record):
    evidence = record["evidence"]
    if type(evidence) is not dict or evidence.get("source") != "independent_pair":
        raise ValueError("unexpected_source")
    expected = example.expected
    requires_plan = type(expected) is dict
    if record["client"] == "declined":
        if set(evidence) != {"source", "reason"} or evidence["reason"] not in (
            "scope",
            "location",
            "order",
            "not_immediate",
            "incomplete",
        ):
            raise ValueError("invalid_refusal")
        return "missed" if requires_plan else "stopped"
    if record["client"] != "opinion" or set(evidence) != {"source", "goals"}:
        raise ValueError("unconfirmed_review")
    goals = evidence["goals"]
    _validate_goals(example.text, goals)
    if requires_plan:
        return "exact" if goals == expected else "wrong"
    if expected == "no_dual_power" and any(g["op"] not in ("on", "off") for g in goals.values()):
        return "unresolved"
    return "unwanted"


def summarize(cases, records, *, worker):
    """Accept out-of-order completions once each, checking request and artifact identity."""
    totals, _ = _measure(cases, records, worker)
    return totals


def compare(cases, before, after, *, before_worker, after_worker):
    """Separate losses from gains even if both versions have the same pass rate.

    Only compare latency for the same complete, correct plans. A quick refusal
    or an error must not show up as a speedup. Positive deltas mean slower.
    """
    baseline, left = _measure(cases, before, before_worker)
    candidate, right = _measure(cases, after, after_worker)
    gained = Counter()
    deltas = []
    for index, (old, old_ms) in left.items():
        new, new_ms = right[index]
        if old != new:
            gained[new] += 1
        elif old == "exact":
            deltas.append(new_ms - old_ms)
    return Comparison(
        before=baseline,
        after=candidate,
        retained_exact=len(deltas),
        lost_exact=baseline.exact - len(deltas),
        gained_exact=gained["exact"],
        new_wrong=gained["wrong"],
        new_unwanted=gained["unwanted"],
        new_unresolved=gained["unresolved"],
        retained_median_delta_ms=median(deltas) if deltas else None,
    )


def _measure(cases, records, worker):
    if not cases or type(worker) is not str or not re.fullmatch("[a-f0-9]{64}", worker):
        raise ValueError("invalid_manifest")
    digests = []
    actionable = 0
    for example in cases:
        if type(example.text) is not str or not example.text.strip():
            raise ValueError("missing_input")
        digests.append(hashlib.sha256(example.text.encode()).hexdigest())
        if type(example.expected) is dict:
            _validate_goals(example.text, example.expected)
            actionable += 1
        elif example.expected not in ("stop", "no_dual_power"):
            raise ValueError("missing_expectation")
    if len(set(digests)) != len(cases):
        raise ValueError("duplicate_input")
    seen = {}
    counts = Counter()
    times = []
    for record in records:
        if type(record) is not dict:
            raise ValueError("invalid_receipt")
        index = record.get("index")
        if (
            type(index) is not int
            or not 0 <= index < len(cases)
            or index in seen
            or record.get("run") != worker
            or record.get("digest") != digests[index]
        ):
            raise ValueError("mismatched_receipt")
        if set(record) == {"index", "run", "digest", "failure"}:
            if type(record["failure"]) is not str or not record["failure"].strip():
                raise ValueError("invalid_failure")
            counts["errors"] += 1
            seen[index] = ("errors", None)
            continue
        if (
            set(record) != {"index", "run", "digest", "ms", "trip", "client", "evidence"}
            or any(type(record[k]) is not int or record[k] < 0 for k in ("ms", "trip"))
            or record["ms"] > 15000
        ):
            raise ValueError("invalid_receipt")
        outcome = _outcome(cases[index], record)
        seen[index] = (outcome, record["ms"])
        counts[outcome] += 1
        times.append(record["ms"])
    if len(seen) != len(cases):
        raise ValueError("missing_receipts")
    totals = Totals(
        len(cases),
        actionable,
        counts["exact"],
        counts["missed"],
        counts["wrong"],
        len(cases) - actionable,
        counts["stopped"],
        counts["unwanted"],
        counts["unresolved"],
        counts["errors"],
        median(times) if times else None,
        sorted(times)[(95 * len(times) - 1) // 100] if times else None,
    )
    return totals, seen
