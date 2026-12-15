"""Summarize frozen room-level outcomes and one-factor-at-a-time decision changes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from compare_lamp_pair_layouts import best_room_plan, cases, partition_plans
from score_lamp_pair_power import outcome


def agree(values):
    return values[0] if len(set(values)) == 1 else None


def summarize(root, arm):
    corpus = cases(root)
    path = root / f"layouts126-{arm}.jsonl"
    counts, changes, by_kind = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    order, timings = Counter(), defaultdict(list)
    baseline_matches = Counter()
    original = [json.loads(line) for line in (root / f"{arm}.outputs.jsonl").read_text().splitlines()]
    if len(original) != sum(case["suite"] != "challenge" for case in corpus):
        raise ValueError("Original suite length mismatch")
    parsed = []
    with path.open(encoding="utf8") as handle:
        for i, (line, case) in enumerate(zip(handle, corpus, strict=True)):
            row = json.loads(line)
            if row["i"] != i or set(row["layouts"]) != {"00", "01", "10", "11"}:
                raise ValueError("Missing case or layout")
            layouts = row["layouts"]
            partitions = {k: partition_plans(v["scores"]) for k, v in layouts.items()}
            pools = {k: best_room_plan(v["scores"]) for k, v in layouts.items()}
            if i < len(original):
                # Both previous orders grouped (0,1)/(2,3) and (3,1)/(2,0), respectively.
                forward = partitions["00"][0]
                stable = agree([forward, partitions["11"][1]])
                baseline_matches["forward"] += forward == original[i]["forward"]
                baseline_matches["stable"] += stable == original[i]["stable"]
            plans = {
                "single_partition": partitions["00"][0],
                "all_pairs": pools["00"],
                "both_option_orders": agree([pools["00"], pools["01"]]),
                "all_orders": agree(list(pools.values())),
            }
            group = case["kind"] if case["want"] is not None else "control"
            for strategy, plan in plans.items():
                result = outcome(case, plan)
                counts[f"{case['suite']}/{group}/{strategy}"][result] += 1
                if result == "unwanted":
                    by_kind[strategy][case["kind"]] += 1
            for variant, ms in ((k, v["ms"]) for k, v in layouts.items()):
                timings[variant].append(ms)
            # Compare the same partition against exactly one change. Count observations, not unique prompts.
            for factor, left, right in (("options", "00", "01"), ("recipient_order", "00", "10")):
                for a, b in zip(partitions[left], partitions[right], strict=True):
                    changes[f"{group}/{factor}"]["comparisons"] += 1
                    changes[f"{group}/{factor}"]["different"] += a != b
                order[f"{factor}_pool_different"] += pools[left] != pools[right]
            for left, right in ((0, 1), (0, 2), (1, 2)):
                changes[f"{group}/partners"]["comparisons"] += 1
                changes[f"{group}/partners"]["different"] += partitions["00"][left] != partitions["00"][right]
            parsed.append(plans)

    toggled_pairs = Counter()
    begin = len(original)
    for room in range(2):
        for a, b in ((0, 1), (2, 3)):
            left, right = begin + 16 * room + a, begin + 16 * room + b
            for strategy in parsed[left]:
                toggled_pairs[strategy] += (
                    parsed[left][strategy] == corpus[left]["want"]
                    and parsed[right][strategy] == corpus[right]["want"]
                )
    return dict(
        arm=arm,
        cases=len(corpus),
        baseline_matches=baseline_matches,
        groups=counts,
        differences=changes,
        pool_differences=order,
        unwanted_kinds=by_kind,
        swapped_both_correct=toggled_pairs,
        batch6_median_ms={k: round(median(v), 1) for k, v in timings.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["reference", "evaluate"])
    parser.add_argument("--root", type=Path, default=Path("/job"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.arm)))
