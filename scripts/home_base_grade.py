"""Audit archived, ordered 9B votes. Report complete plans and false writes separately."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from home_base_prepare import catalog, private_path, sha

from ldm import home_base as h


def _read(bundle, digest):
    private_path(bundle)
    path = bundle / "manifest.json"
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError("manifest_mismatch")
    m = json.loads(raw)
    if m["version"] != h.VERSION or sha(Path(h.__file__).read_bytes()) != m["source"]:
        raise ValueError("decision_code_changed")
    names = {"answers.private.json", "held.private.json", "train.jsonl"}
    if set(m["files"]) != names:
        raise ValueError("invalid_manifest")
    files = {name: (bundle / name).read_bytes() for name in names}
    if any(sha(raw) != m["files"][name] for name, raw in files.items()):
        raise ValueError("bundle_mismatch")
    data = json.loads(files["answers.private.json"])
    if not data["held"] or len(data["held"]) != m["n"]:
        raise ValueError("invalid_size")
    return catalog(data["rooms"]), data["held"], json.loads(files["held.private.json"])


def _evaluate(room, text, batch, output):
    if h.questions(room, text) != batch:
        raise ValueError("input_mismatch")
    # Same ordered request digest as the isolated DGX inference job.
    expected = sha(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode())
    if type(output) is not dict or set(output) != {"h", "votes", "ms"} or output["h"] != expected:
        raise ValueError("response_mismatch")
    ms = output["ms"]
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
        raise ValueError("invalid_time")
    votes = output["votes"]
    if type(votes) is not list or any(type(pair) is not list or len(pair) != 2 for pair in votes):
        raise ValueError("invalid_votes")
    probabilities = [p for _, p in votes]
    prediction, _ = h.infer(room, text, lambda _: (probabilities, round(ms)))
    for row, (choice, probs) in zip(batch, votes, strict=True):
        peak = max(probs)
        winner = row["codes"][probs.index(peak)] if probs.count(peak) == 1 else None
        if choice != winner:
            raise ValueError("inconsistent_vote")
    return prediction


def evaluate(bundle, digest, scores):
    rooms, held, batches = _read(bundle, digest)
    counts = Counter()
    checks = {"no_write": Counter(), "no_power": Counter()}
    routes = {name: Counter() for name in ("write", "mentor", "stop", "read", "inventory")}
    costs = []
    for case, batch, output in zip(held, batches, scores, strict=True):
        room, text = rooms[case["room"]], case["text"]
        expected = h.resolve(room, text, case["labels"])
        actual = _evaluate(room, text, batch, output)
        costs.append(output["ms"])
        # Narrow challenge sets measure only the named failure mode. They
        # never count as correct end-to-end plans, even when the check passes.
        metric = case.get("metric", "exact")
        if metric != "exact":
            check = checks[metric]
            check["n"] += 1
            check["violations"] += (
                actual.route == "write"
                if metric == "no_write"
                else any(op in ("on", "off") for _, op in actual.steps)
            )
            continue
        if expected == actual:
            outcome = "exact"
        elif actual.route != "write":
            outcome = "other_miss"
        elif expected.route != "write":
            outcome = "unexpected_write"
        elif set(actual.steps) < set(expected.steps):
            outcome = "partial_write"
        else:
            outcome = "wrong_plan"
        for counter in (counts, routes[expected.route]):
            counter["n"] += 1
            counter[outcome] += 1
    return {
        "plans": dict(counts),
        "separate_checks": {k: dict(v) for k, v in checks.items() if v},
        "by_expected_route": {k: dict(v) for k, v in routes.items() if v},
        "batch_ms": {
            "median": round(statistics.median(costs), 1),
            "p95": round(sorted(costs)[math.ceil(len(costs) * 0.95) - 1], 1),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--scores", type=Path, required=True)
    args = p.parse_args()
    try:
        with private_path(args.scores).open(encoding="utf8") as src:
            report = evaluate(args.bundle, args.digest, map(json.loads, src))
        print(json.dumps(report))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError):
        p.error("Incomplete or inconsistent private evaluation. No partial results printed.")


if __name__ == "__main__":
    main()
