"""Paired audit of counterfactual plans. No device traffic or write path."""

from collections import Counter
import json
from math import isfinite
from statistics import median
from time import perf_counter

from lamp_plan_review import assess, review_views

ARMS = (False, True)
CASES = frozenset({"exact", "reverse", "swap", "extra", "omit", "negative"})


def compare(rows, infer):
    """Use both inventory orders per arm. Alternate arm order for timing."""
    for index, row in enumerate(rows):
        if row["case"] not in CASES:
            raise ValueError("Unlabeled plan")
        args = row["text"], row["names"], row["targets"], row["action"]
        for trained in ARMS[::(-1 if index % 2 else 1)]:
            inputs = review_views(*args)
            start = perf_counter()
            answers = infer(inputs, trained=trained)
            elapsed = round((perf_counter() - start) * 1000, 3)
            result = assess(*args, answers)
            yield dict(i=index, trained=trained, case=row["case"], kind=row.get("kind", "held"),
                       ix=row.get("ix", index), ms=elapsed, **result)


def summarize(rows, expected):
    records = {}
    for r in rows:
        index, trained = r["i"], r["trained"]
        if type(index) is not int or type(trained) is not bool or (index, trained) in records:
            raise ValueError("Duplicate or unmarked comparison")
        if r["case"] not in CASES or any(type(r[k]) is not bool for k in ("consistent", "agree", "match")):
            raise ValueError("Incomplete result")
        if r["consistent"] != (r["agree"] and r["match"]):
            raise ValueError("Inconsistent votes")
        if type(r["ms"]) not in (int, float) or not isfinite(r["ms"]) or r["ms"] <= 0:
            raise ValueError("Missing observed inference time")
        records[index, trained] = r
    if set(records) != {(i, a) for i in range(sum(expected.values())) for a in ARMS}:
        raise ValueError("Incomplete comparison")
    for i in range(len(records) // 2):
        if any(records[i, False][k] != records[i, True][k] for k in ("case", "kind", "ix")):
            raise ValueError("Different test cases in the two arms")
    out = {}
    for trained, label in zip(ARMS, ("parent", "trained"), strict=True):
        samples = [r for (_, arm), r in records.items() if arm == trained]
        if Counter(r["case"] for r in samples) != expected:
            raise ValueError("Unexpected cases")
        out[label] = {
            "median_ms": median(r["ms"] for r in samples),
            **{k: dict(Counter(r["case"] for r in samples if r[k])) for k in ("agree", "match", "consistent")},
        }
    return out


def run(rows, path, infer, expected):
    if Counter(r["case"] for r in rows) != expected:
        raise ValueError("Case mix changed")
    with path.open("x", encoding="utf8") as f:
        for result in compare(rows, infer):
            print(json.dumps(result), file=f, flush=True)
    with path.open(encoding="utf8") as f:
        return summarize(map(json.loads, f), expected)
