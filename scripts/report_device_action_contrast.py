"""Report full instructions, unsafe proposals and candidate-order sensitivity from a frozen replay."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(cases, predictions):
    votes = {(row["id"], row["reverse"]): row for row in predictions}
    required = {(case["id"], order) for case in cases for order in (False, True)}
    if set(votes) != required or len(votes) != len(predictions) or len(required) != 2 * len(cases):
        raise ValueError("Missing or duplicate case/order receipt")
    def cohort(rows):
        exact = wrong = complete = operate = abstained = disagreement = 0
        timings = []
        for case in rows:
            goal = {name: power for name, power in case["powers"].items() if power != "keep"}
            if case["coverage"] != "now":
                goal = {}
            elif case["position"] != "keep":
                goal[case["curtain"]] = case["position"]
            first, second = (votes[case["id"], order] for order in (False, True))
            agree = first["plan"] == second["plan"]
            result = first["plan"] if agree else {}
            disagreement += not agree
            operate += bool(goal)
            exact += result == goal
            complete += bool(goal) and result == goal
            wrong += bool(result) and result != goal
            abstained += bool(goal) and not result
            timings.extend(r["elapsed_ms"] for r in (first, second) if not r.get("tie"))
        return dict(cases=len(rows), exact=exact, requested=operate, complete=complete,
                    incorrect_nonempty=wrong, missed=abstained, order_disagreement=disagreement,
                    single_score_median_ms=statistics.median(timings) if timings else None)
    return {name: cohort([c for c in cases if c["cohort"] == name]) for name in sorted({c["cohort"] for c in cases})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("outputs", type=Path, nargs="+")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_bytes())
    for path in args.outputs:
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        print(path.stem, json.dumps(summarize(cases, rows)))
