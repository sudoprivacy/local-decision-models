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
    timings, orders, members, changed_work, combined = [], [[], []], [], [], []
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
            # Some isolated trials charge both scope and polarity to the first
            # call. Only compare the same work, including speculative misses.
            if any(c.get("joint") or c.get("used") for c in left + right):
                stages = {"member_votes", "named_open_votes", "choose_direction"}
                combined.append(tuple(sum(c["ms"] for c in run if c["step"] in stages)
                                      for run in (left, right)))
            else:
                members.append(tuple(sum(c["ms"] for c in run if c["step"] == "member_votes")
                                     for run in (left, right)))
    return dict(scope="isolated_scorer", warmup_pairs=warmup_pairs, baseline_correct=correct[0],
                candidate_correct=correct[1], regressions=regressed, improvements=improved,
                identical_decisions=same_decision, identical_scores=same_votes,
                changed_call_layout=len(changed_work), elapsed=_stats(timings),
                baseline_first=_stats(orders[0]), candidate_first=_stats(orders[1]), member_steps=_stats(members),
                scope_and_direction_steps=_stats(combined))


def summarize_layer_replay(records, *, expected_pairs, warmup_pairs=2):
    """Compare paired subcomputations against both original forwards.

    A trial separately replays the two inputs, then jointly, reversing that
    order on odd indices. The response always comes from the original model.
    Do not count replay time as a speedup for the enclosing provider request.
    """
    base = summarize(records, expected_pairs=expected_pairs, warmup_pairs=warmup_pairs)
    times, orders = [], [[], []]
    changed = [0, 0]
    blocks = [0, 0]
    elements = [0, 0]
    for i in range(warmup_pairs + expected_pairs):
        pair = records[2 * i:2 * i + 2]
        ref, trial = pair[i % 2], pair[1 - i % 2]
        comparisons = [c["comparison"] for c in trial["calls"] if "comparison" in c]
        if len(comparisons) != 1 or any("comparison" in c for c in ref["calls"]):
            raise ValueError("expected one paired layer replay in the trial only")
        comp = comparisons[0]
        if not isinstance(comp, dict) or not {"separate", "joined"} <= comp.keys():
            raise ValueError("missing layer replay arm")
        for j, key in enumerate(("separate", "joined")):
            arm = comp[key]
            if not isinstance(arm, list) or len(arm) != 3:
                raise ValueError("expected time, mismatched elements and affected layer outputs")
            ms, diff, count = arm
            if (not _number(ms) or ms == 0 or type(diff) is not int or type(count) is not int
                    or not 0 <= count <= 64 or diff < count or bool(count) != bool(diff)):
                raise ValueError("invalid comparison against a pair of 32-layer passes")
            if i >= warmup_pairs:
                changed[j] += count > 0
                blocks[j] += count
                elements[j] += diff
        if i >= warmup_pairs:
            timing = comp["separate"][0], comp["joined"][0]
            times.append(timing)
            orders[i % 2].append(timing)
    return dict(scope="isolated_layer_replay", warmup_pairs=warmup_pairs, elapsed=_stats(times),
                separate_first=_stats(orders[0]), joined_first=_stats(orders[1]),
                separate_changed=changed[0], joined_changed=changed[1],
                affected_layer_outputs=blocks, different_elements=elements,
                original_equal_decisions=base["identical_decisions"],
                original_equal_scores=base["identical_scores"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pairs", type=int, required=True, help="measured pairs, excluding warmup")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--layer-replay", action="store_true", help="time only the two isolated layer replays")
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in args.path.read_bytes().splitlines()]
        aggregate = summarize_layer_replay if args.layer_replay else summarize
        report = aggregate(rows, expected_pairs=args.pairs, warmup_pairs=args.warmup)
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        parser.error("incomplete or invalid private scorer replay")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
