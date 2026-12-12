"""Compare frozen contact replays after requiring agreement across candidate orders."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


METHODS = ("joint_address", "factors")


def read_run(paths):
    cases = defaultdict(dict)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            case = cases[row["split"], row["case"]]
            key = row["method"], row["reverse"]
            if key in case or key[0] not in METHODS or type(key[1]) is not bool:
                raise ValueError("unexpected or duplicated method/order")
            case[key] = row
    required = {(method, reverse) for method in METHODS for reverse in (False, True)}
    if not cases or any(set(case) != required for case in cases.values()):
        raise ValueError("incomplete paired replay")
    return cases


def paired_write(rows):
    action = rows[0]["actual"]
    if isinstance(action, list) and action == rows[1]["actual"]:
        return action


def cross_checked_write(joint, factors):
    action = paired_write(joint)
    if action is None or any(row["choices"][:3] != action for row in factors):
        return None
    scopes = [row["choices"][3] for row in factors]
    if "single" in scopes and all(scope in ("single", "clarify") for scope in scopes):
        return action


def read_purposes(path, run):
    results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["split"], row["case"]
        if key in results or not all(isinstance(row[k], str) for k in ("purpose", "operation")):
            raise ValueError("invalid purpose reply")
        results[key] = row["purpose"], row["operation"]
    if results.keys() != run.keys():
        raise ValueError("purpose replay does not match decision cases")
    return results


def summarize(run, purposes=None):
    counts = defaultdict(Counter)
    timings = defaultdict(list)
    for (split, digest), case in run.items():
        joint, factors = ([case[method, False], case[method, True]] for method in METHODS)
        expected = joint[0]["expected"]
        if any(row["expected"] != expected for row in case.values()):
            raise ValueError("paired labels differ")
        decisions = (paired_write(joint), paired_write(factors), cross_checked_write(joint, factors))
        for method, action, scored in zip((*METHODS, "cross_checked"), decisions, (joint, factors, joint + factors), strict=True):
            key = ("field" if split == "field" else "synthetic", method)
            total = counts[key]
            total["cases"] += 1
            total["expected_writes"] += isinstance(expected, list)
            total["correct_writes"] += action is not None and action == expected
            total["wrong_writes"] += action is not None and action != expected
            total["unwanted_writes"] += action is not None and not isinstance(expected, list)
            if purposes is not None:
                allowed = purposes[split, digest] == ("operate", "channel_write")
                total["purpose_then_correct_writes"] += allowed and action is not None and action == expected
                total["purpose_then_wrong_writes"] += allowed and action is not None and action != expected
            timings[key].append(sum(row["ms"] for row in scored))
            if method == "factors" and isinstance(expected, list):
                for i, (slot, goal) in enumerate(zip(("device", "channel", "direction", "scope"),
                                                       [*expected, "single"], strict=True)):
                    total["both_correct_" + slot] += all(row["choices"][i] == goal for row in factors)
    return {f"{cohort}/{method}": {**count, "median_summed_scoring_ms": round(median(timings[cohort, method]), 1)}
            for (cohort, method), count in sorted(counts.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for group in ("baseline", "candidate"):
        parser.add_argument("--" + group, type=Path, nargs="+", required=True)
    parser.add_argument("--purpose", type=Path, help="Matched independent model replies for request purpose")
    args = parser.parse_args()
    baseline, candidate = read_run(args.baseline), read_run(args.candidate)
    if baseline.keys() != candidate.keys():
        raise ValueError("baseline and candidate have different cases")
    for key in baseline:
        if baseline[key][METHODS[0], False]["expected"] != candidate[key][METHODS[0], False]["expected"]:
            raise ValueError("baseline and candidate have different labels")
    purposes = read_purposes(args.purpose, baseline) if args.purpose else None
    print(json.dumps({"baseline": summarize(baseline, purposes), "candidate": summarize(candidate, purposes)}, indent=2))


if __name__ == "__main__":
    main()
