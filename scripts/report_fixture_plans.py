"""Compare two completed fixture-plan evaluations without printing names or user requests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def by_id(records):
    index = {row["id"]: row for row in records}
    if len(index) != len(records):
        raise ValueError("Duplicate case ID in evaluation")
    return index


def evaluate(cases, results):
    cases = by_id(cases)
    results = by_id(results)
    if not cases or results.keys() != cases.keys():
        raise ValueError("A result is required for every frozen case")
    counts = Counter()
    elapsed = []
    exact_by_text = defaultdict(list)
    for key, case in cases.items():
        result = results[key]
        want = {name: goal for name, goal in case["powers"].items() if goal != "keep"}
        if case["position"] not in ("other", "keep"):
            want[case["curtain"]] = case["position"]
        if case["coverage"] != "now":
            want = {}
        plan = result["plan"]
        if not isinstance(plan, dict) or type(result["ms"]) is not int or result["ms"] < 0:
            raise ValueError("Invalid result")
        exact = plan == want
        exact_by_text[case["text"]].append(exact)
        elapsed.append(result["ms"])
        if not want:
            counts["control_requests"] += 1
            counts["control_nonempty"] += bool(plan)
        else:
            counts["operation_requests"] += 1
            if exact:
                counts["operation_exact"] += 1
            elif not plan:
                counts["operation_empty"] += 1
            elif plan.items() < want.items():
                counts["operation_incomplete"] += 1
            else:
                counts["operation_incorrect"] += 1
    counts["distinct_requests"] = len(exact_by_text)
    counts["distinct_exact_in_all_presentations"] = sum(all(rows) for rows in exact_by_text.values())
    return {**counts, "median_ms": median(elapsed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_bytes())
    for file in args.results:
        rows = [json.loads(line) for line in file.read_bytes().splitlines()]
        print(json.dumps({"evaluation": file.name, **evaluate(cases, rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
