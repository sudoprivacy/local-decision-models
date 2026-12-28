"""Offline ablations on blind, text-bound coverage answers. Only totals leave the audit.

Read two full score arrays for one frozen turn-review bundle, then exactly one
JSONL answer [ordinal, text_sha256, raw_reply, milliseconds] per union write
in held order. The caller pins the answer file independently of the bundle.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import home_base_coverage as coverage
import home_base_lamp_groups as groups
import home_base_turn as turn
from home_base_grade import _evaluate, _outcome, _paired, _read
from home_base_prepare import private_path, sha
from home_base_review import WRITE_ERRORS

from ldm import home_base as h

LEVELS = {
    "names": {"invalid", "names", "coverage"},
    "scope": {"invalid", "names", "coverage", "extent"},
    "full": {"invalid", "names", "coverage", "extent", "timing"},
}


def _record(record, index, text):
    if type(record) is not list or len(record) != 4:
        raise ValueError("bad_record")
    ordinal, digest, reply, ms = record
    if type(ordinal) is not int or ordinal != index or sha(text.encode()) != digest:
        raise ValueError("wrong_binding")
    if type(ms) not in (float, int) or not math.isfinite(ms) or ms <= 0 or type(reply) is not str:
        raise ValueError("invalid_result")
    return reply, ms


def extra_evidence(named, text, raw):
    """Post-hoc diagnostic only. Silence and disagreement cannot clear a proposal."""
    try:
        extracted = coverage.parse(text, raw).names
    except ValueError:
        return "invalid"
    named = frozenset(named)
    if not named:
        return "empty"
    if not named <= extracted:
        return "missing"
    return "extra" if named < extracted else "same"


def _count(results, room, text, proposal, expected, metric, raw):
    before = _outcome(expected, proposal, metric)
    is_write = proposal.route == "write"
    signals = frozenset()
    if is_write:
        try:
            signals = coverage.disagreements(room, text, proposal, raw)
        except ValueError:
            signals = {"invalid"}
    bucket = results.setdefault(metric, {name: Counter() for name in LEVELS})
    if is_write:
        evidence = extra_evidence([d.name for d in h._references(room, text)], text, raw)
        label = "error" if before in WRITE_ERRORS else before
        bucket.setdefault("exploratory", Counter())[f"{evidence}_{label}"] += 1
    for name, checks in LEVELS.items():
        veto = bool(signals & checks)
        after = _outcome(expected, h.Decision("stop") if veto else proposal, metric)
        counts = bucket[name]
        _paired(counts, before, after)
        counts["proposed"] += is_write
        counts["invalid_review"] += "invalid" in signals
        counts["withheld"] += veto
        counts["errors_before"] += before in WRITE_ERRORS
        counts["errors_after"] += after in WRITE_ERRORS
        if metric == "exact":
            counts["correct_before"] += before == "exact"
            counts["correct_after"] += after == "exact"
            counts["correct_writes_before"] += is_write and before == "exact"
            counts["correct_writes_after"] += is_write and not veto and after == "exact"


def evaluate(bundle, digest, reference, candidate, answers, answer_digest):
    if sha(answers) != answer_digest:
        raise ValueError("answer_digest_mismatch")
    rooms, held, inputs = _read(bundle, digest, lamp_groups=True, turn_review=True)
    records = iter(answers.splitlines())
    timings = []
    results = {"reference": {}, "candidate": {}}
    for case, batch, a, b in zip(held, inputs, reference, candidate, strict=True):
        text = case["text"]
        room = rooms[case["room"]]
        metric = case.get("metric", "exact")
        expected = groups.resolve(room, text, case["labels"])
        proposals = [_evaluate(room, text, batch, score, interface=turn) for score in (a, b)]
        reply = None
        if any(p.route == "write" for p in proposals):
            record = next(records, None)
            if record is None:
                raise ValueError("missing_review")
            reply, ms = _record(json.loads(record), len(timings), text)
            timings.append(ms)
        for arm, proposal in zip(results.values(), proposals, strict=True):
            _count(arm, room, text, proposal, expected, metric, reply)
    if next(records, None) is not None:
        raise ValueError("unexpected_review")
    result = {"held": len(held), "reviewed": len(timings), **results}
    if timings:
        result["review_ms"] = {
            "median": statistics.median(timings),
            "p95": sorted(timings)[math.ceil(len(timings) * 0.95) - 1],
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "reference", "candidate", "answers"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--answer-digest", required=True)
    args = p.parse_args()
    try:
        output = evaluate(
            args.bundle,
            args.digest,
            json.loads(private_path(args.reference).read_bytes()),
            json.loads(private_path(args.candidate).read_bytes()),
            private_path(args.answers).read_bytes(),
            args.answer_digest,
        )
    except (ValueError, OSError, KeyError, IndexError, OverflowError, TypeError, RecursionError):
        p.error("Invalid or incomplete private coverage inputs. No partial results printed.")
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
