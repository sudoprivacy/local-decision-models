"""Evaluate the residential checkpoint on one registered room snapshot, without a gateway client."""

import argparse
import json
import math
import os
import random
from functools import partial
from pathlib import Path

from home_room_selection import select_room_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "adapter", "snapshot", "cases", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--shuffle-seed", type=int, help="Add one reproducibly shuffled presentation per case")
    args = parser.parse_args()
    from home_target_score import load_engine, score_options

    snapshot = json.loads(args.snapshot.read_bytes())
    cases = json.loads(args.cases.read_bytes())
    engine = load_engine(args.model, args.adapter)
    engine.template.truncation_strategy = "raise"

    def choose(inputs, question, options, reverse, rng):
        order = list(options)
        if rng is not None:
            rng.shuffle(order)
        elif reverse:
            order.reverse()
        result = score_options(engine, inputs, {"question": question, "options": [options[k] for k in order]})
        probs = result["probabilities"]
        if (
            len(probs) != len(order)
            or not all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
            or abs(sum(probs) - 1) > 1e-4
            or probs.count(max(probs)) != 1
        ):
            raise ValueError("invalid checkpoint distribution")
        return order[probs.index(max(probs))], round(result["latency_ms"])

    with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as dest:
        for case in cases:
            orders = (False, True) if args.shuffle_seed is None else (False, True, None)
            for reverse in orders:
                rng = random.Random(f"{args.shuffle_seed}:{case['id']}") if reverse is None else None
                result = select_room_action(case["text"], snapshot, partial(choose, reverse=reverse, rng=rng))
                row = {
                    "case": case["id"],
                    "reverse": reverse,
                    **result,
                    "correct": [result["target"], result["action"]] in case["accepted"],
                }
                if rng is not None:
                    row["shuffle_seed"] = args.shuffle_seed
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                dest.flush()


if __name__ == "__main__":
    main()
