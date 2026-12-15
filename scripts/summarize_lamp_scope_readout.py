"""Compare matched plans from the frozen model and its alternate scope readout."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def compare(cases, receipts, key):
    if len(receipts) != len(cases):
        raise ValueError("Every case needs a receipt")
    counts = Counter()
    latency = []
    for row, saved in zip(cases, receipts, strict=True):
        wanted = row["want"]
        levels = [saved[k] for k in ("original", "reversed")]
        plans = [r[key] for r in levels]
        stable = plans[0] if plans[0] == plans[1] else None
        counts["order_disagreements"] += plans[0] != plans[1]
        if wanted is None:
            counts["non_power"] += 1
            counts["unwanted_in_both"] += stable is not None
            counts["unwanted_in_either"] += any(plan is not None for plan in plans)
        else:
            counts["immediate"] += 1
            counts["correct_in_both"] += stable == wanted
            counts["wrong_plan_in_both"] += stable is not None and stable != wanted
        latency.extend(r["ms"] for r in levels)
    return {**counts, "ms_per_pass_median": round(median(latency), 1)}


def audit(root, previous):
    held = json.loads((root / "held.private.json").read_bytes())
    n = json.loads((root / "design.json").read_bytes())["original_count"]
    rows = [json.loads(l) for l in (root / "result.private.jsonl").read_bytes().splitlines()]
    old = [json.loads(l) for l in previous.read_bytes().splitlines()]
    if len(old) != n or [r["i"] for r in rows] != list(range(len(held))):
        raise ValueError("Incomplete historical or prospective comparison")
    for i, (baseline, row) in enumerate(zip(old, rows[:n], strict=True)):
        if baseline["i"] != i:
            raise ValueError("Mismatched historical row")
        for order in ("original", "reversed"):
            a, b = baseline[order], row[order]
            previous_native = a.get("original_plan", a["plan"])
            if (a["scope"], a["members"], previous_native) != (b["scope"], b["members"], b["original_plan"]):
                raise ValueError(f"Unchanged decision fields failed to reproduce at row {i}")
    report = {}
    for suite, sl in (("historical", slice(0, n)), ("prospective", slice(n, None))):
        report[suite] = {key: compare(held[sl], rows[sl], key) for key in ["original_plan", "plan"]}
    if old and "original_plan" in old[0]["original"]:
        report["previous_readout_on_historical"] = compare(held[:n], old, "plan")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    opt = p.parse_args()
    print(json.dumps(audit(opt.root, opt.previous), indent=2))
