"""Summarize alternating DGX scorer replays without exporting the private cases.

An index is one input and the same room snapshot in both modes. Compare the
whole (scene, room) decision and every ordered option score, not just the
winning action. Times cover the isolated provider, never browser or device IO.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _validate(row, index, mode):
    if (type(row["i"]) is not int or row["i"] != index or type(row["m"]) is not int or row["m"] != mode
            or type(row["ok"]) is not bool or not _number(row["elapsed"])
            or not isinstance(row["g"], str) or not row["g"]
            or not isinstance(row["content"], list) or len(row["content"]) != 2
            or not all(isinstance(entry, dict) and entry for entry in row["content"])
            or not isinstance(row["calls"], list) or not row["calls"]):
        raise ValueError("invalid, missing, or out-of-order scorer replay")
    for call in row["calls"]:
        if (type(call["m"]) is not int or call["m"] != mode or not _number(call["ms"])
                or not isinstance(call["step"], str) or not call["step"]
                or type(call["n"]) is not int or call["n"] <= 0
                or not isinstance(call["votes"], list) or len(call["votes"]) != call["n"]
                or any(not isinstance(options, list) or not options or
                       not all(_number(p) and p <= 1 for p in options) for options in call["votes"])):
            raise ValueError("missing or invalid option scores")


def _stats(times):
    if not times:
        return {"pairs": 0}
    savings = [base - candidate for base, candidate in times]
    return dict(pairs=len(times), faster=sum(s > 0 for s in savings),
                baseline_ms=round(median(x for x, _ in times), 3),
                candidate_ms=round(median(y for _, y in times), 3),
                saved_ms=round(median(savings), 3))


def summarize(records, *, expected_pairs, warmup_pairs=2):
    """Reject incomplete runs including a missing tail. Never group by private input."""
    if (type(expected_pairs) is not int or expected_pairs <= 0 or type(warmup_pairs) is not int
            or warmup_pairs < 0 or len(records) != 2 * (expected_pairs + warmup_pairs)):
        raise ValueError("bad replay size")
    timings, orders, members, changed_work = [], [[], []], [], []
    correct = [0, 0]
    same_decision = same_votes = regressed = improved = 0
    for i in range(warmup_pairs + expected_pairs):
        pair = records[2 * i:2 * i + 2]
        first = i % 2
        for j, row in enumerate(pair):
            _validate(row, i, first ^ j)
        base, candidate = pair[first], pair[1 - first]
        if base["g"] != candidate["g"]:
            raise ValueError("mismatched pair")
        if i < warmup_pairs:
            continue
        for mode, row in enumerate((base, candidate)):
            correct[mode] += int(row["ok"])
        regressed += base["ok"] and not candidate["ok"]
        improved += candidate["ok"] and not base["ok"]
        same_decision += base["content"] == candidate["content"]
        left, right = base["calls"], candidate["calls"]
        aligned = ([(x["step"], x["n"]) for x in left] == [(x["step"], x["n"]) for x in right])
        same_votes += aligned and [c["votes"] for c in left] == [c["votes"] for c in right]
        elapsed = (base["elapsed"], candidate["elapsed"])
        timings.append(elapsed)
        orders[first].append(elapsed)
        if not aligned:
            changed_work.append(elapsed)
        elif any(c["step"] == "member_votes" for c in left):
            # Include repeated scope checks in the same turn exactly once.
            members.append(tuple(sum(c["ms"] for c in run if c["step"] == "member_votes")
                                 for run in (left, right)))
    return dict(scope="isolated_scorer", warmup_pairs=warmup_pairs, baseline_correct=correct[0],
                candidate_correct=correct[1], regressions=regressed, improvements=improved,
                identical_decisions=same_decision, identical_scores=same_votes,
                changed_call_layout=len(changed_work), elapsed=_stats(timings),
                baseline_first=_stats(orders[0]), candidate_first=_stats(orders[1]), member_steps=_stats(members))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pairs", type=int, required=True, help="measured pairs, excluding warmup")
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in args.path.read_bytes().splitlines()]
        report = summarize(rows, expected_pairs=args.pairs, warmup_pairs=args.warmup)
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        parser.error("incomplete or invalid private scorer replay")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
