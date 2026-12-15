"""Evaluate pair assignments in two partitions of the room without a device transport."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from lamp_pair_power import CHOICES, combine, question

PARTITIONS = (((0, 1), (2, 3)), ((3, 1), (2, 0)))


def outcome(case, answer):
    if answer == case["want"]:
        return "exact"
    if answer is None:
        return "abstain"
    return "unwanted" if case["want"] is None else "wrong"


def winner(options, probs):
    from home_decision_provider import Scorer, TiedDecision

    try:
        return Scorer.winning_action(probs, options, 0)
    except TiedDecision:
        return None


def score_case(engine, case):
    from home_target_score import option_probabilities, score_option_rows

    questions, orders = [], []
    for i, pairs in enumerate(PARTITIONS):
        options = CHOICES if i == 0 else tuple(reversed(CHOICES))
        for pair in pairs:
            questions.append(question(case["text"], case["names"], pair, options))
            orders.append(options)
    replies, time_ms = score_option_rows(engine, questions)
    votes = [
        winner(options, option_probabilities(reply)) for options, reply in zip(orders, replies, strict=True)
    ]
    first, second = [combine(pairs, votes[2 * i : 2 * i + 2]) for i, pairs in enumerate(PARTITIONS)]
    return first, first if first == second else None, votes, time_ms


def run(root, arm):
    from home_target_score import load_engine
    from swift.model.decision_head import maybe_load_trained_scoring_head

    held = (root / "held.private.json").read_bytes()
    assert hashlib.sha256(held).hexdigest() == json.loads((root / "design.json").read_bytes())["held"]
    adapter = Path("/fixture/adapter")
    if arm == "evaluate":
        done = json.loads((root / "training.json").read_bytes())
        adapter = root / done["checkpoint"]
        assert all(
            hashlib.sha256((adapter / name).read_bytes()).hexdigest() == digest
            for name, digest in done["candidate"].items()
        )
    engine = load_engine(root / "nf4", adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Expected the recorded scoring head")
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    results = defaultdict(Counter)
    times = []
    with (root / f"{arm}.outputs.jsonl").open("x", encoding="utf8") as out:
        for i, case in enumerate(json.loads(held)):
            forward, stable, votes, elapsed = score_case(engine, case)
            group = case["kind"] if case["want"] else "control"
            for mode, plan in (("forward", forward), ("stable", stable)):
                results[f"{case['suite']}/{group}/{mode}"][outcome(case, plan)] += 1
            out.write(json.dumps(dict(i=i, forward=forward, stable=stable, votes=votes, ms=elapsed)) + "\n")
            out.flush()
            times.append(elapsed)
    summary = dict(arm=arm, groups=results, p50_ms=round(median(times), 1), count=len(times))
    (root / f"{arm}.summary.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["reference", "evaluate"])
    parser.add_argument("--root", type=Path, default=Path("/job"))
    args = parser.parse_args()
    run(args.root, args.arm)
