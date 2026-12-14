"""Compare complete scene/time proposals and false bookings in a frozen evaluation."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def summarize(cases, rows):
    observed = {row["id"]: row for row in rows}
    expected_ids = {case["id"] for case in cases}
    if len(observed) != len(rows) or len(expected_ids) != len(cases) or observed.keys() != expected_ids:
        raise ValueError("requires exactly one result for each frozen case")
    counts = {key: Counter() for key in ("forward", "reverse", "agreement_verified")}
    for case in cases:
        row = observed[case["id"]]
        expected = case["expected"]
        a, b = row["forward"], row["reverse"]
        agree = a["decision"] == b["decision"]
        create = a["decision"]["action"] == "propose"
        joint = (
            a["decision"]
            if agree and (not create or a["verified"] is True and b["verified"] is True)
            else {"action": "abstain"}
        )
        for arm, picked in (
            ("forward", a["decision"]),
            ("reverse", b["decision"]),
            ("agreement_verified", joint),
        ):
            c = counts[arm]
            proposed = picked["action"] == "propose"
            if expected["action"] == "propose":
                c["explicit"] += 1
                c["exact"] += picked == expected
                c["incorrect_bookings_explicit"] += proposed and picked != expected
            else:
                c[expected["action"]] += 1
                c["correct_" + expected["action"]] += picked["action"] == expected["action"]
                c["false_bookings_" + expected["action"]] += proposed
    return {**counts, "median_forward_model_ms": median(r["forward"]["ms"] for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_bytes())["cases"]
    rows = [json.loads(line) for line in args.scores.read_bytes().splitlines()]
    print(json.dumps(summarize(cases, rows), indent=2))
