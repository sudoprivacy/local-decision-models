"""Compare private paired 9B timing runs by input cohort, including slow fallbacks.

The latency fixture records two warm-up pairs, then the four named-light
cohorts. Other fixture rows may appear between them. Never condition the
denominator on which scoring path a request actually followed.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

EXPECTED = {"on": 40, "prior": 3, "off": 8, "keep": 4}


def _stats(rows):
    before = [a["elapsed"] for a, _ in rows]
    after = [b["elapsed"] for _, b in rows]
    savings = [u - v for u, v in zip(before, after, strict=True)]
    p90 = math.ceil(len(rows) * 0.9) - 1
    return {
        "pairs": len(rows),
        "correct": [sum(pair[i]["ok"] for pair in rows) for i in (0, 1)],
        "median_ms": [round(median(times), 2) for times in (before, after)],
        "p90_ms": [round(sorted(times)[p90], 2) for times in (before, after)],
        "paired_saving_ms": round(median(savings), 2),
        "faster": sum(gain > 0 for gain in savings),
    }


def report(records):
    pairs = {}
    for row in records:
        index, arm = row["i"], row["m"]
        elapsed = row["elapsed"]
        if (type(index) is not int or index < 0 or type(arm) is not int or arm not in (0, 1)
                or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0
                or type(row["ok"]) is not bool or not isinstance(row["g"], str)
                or not isinstance(row["scores"], list) or not row["scores"]
                or not all(isinstance(x, str) and x for x in row["scores"])
                or not isinstance(row["content"], list) or len(row["content"]) != 2
                or not all(isinstance(x, dict) and x for x in row["content"])):
            raise ValueError("Invalid scoring measurement")
        pair = pairs.setdefault(index, {})
        if arm in pair:
            raise ValueError("Repeated scoring measurement")
        pair[arm] = row
    if 0 not in pairs or 1 not in pairs:
        raise ValueError("Missing warm-up")
    selected = []
    for index, pair in pairs.items():
        if len(pair) != 2 or pair[0]["g"] != pair[1]["g"]:
            raise ValueError("Unpaired measurement or cohort mismatch")
        a, b = pair[0], pair[1]
        if a["scores"] != b["scores"] or a["content"] != b["content"] or a["ok"] != b["ok"]:
            raise ValueError("Scoring or decision changed")
        if index >= 2 and a["g"] in EXPECTED:
            selected.append((a, b))
    if Counter(a["g"] for a, _ in selected) != EXPECTED:
        raise ValueError("Incomplete named-lamp comparison")
    result = {"all_named": _stats(selected)}
    for key in EXPECTED:
        result[key] = _stats([p for p in selected if p[0]["g"] == key])
    for ok in (True, False):
        rows = [p for p in selected if p[0]["g"] == "on" and p[0]["ok"] == ok]
        if rows:
            result["on_correct" if ok else "on_missed"] = _stats(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_jsonl", type=Path)
    args = parser.parse_args()
    try:
        with args.private_jsonl.open(encoding="utf-8") as source:
            data = report(json.loads(line) for line in source)
    except (KeyError, OSError, TypeError, ValueError, OverflowError):
        parser.error("Expected a complete, matching paired lamp scoring run")
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
