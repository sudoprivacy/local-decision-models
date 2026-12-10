"""Score whole held-out utterances and individual lamps through the same trained decision head."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from home_decision_provider import Scorer, TiedDecision
from home_room_selection import lamp_member_question
from home_target_score import load_engine, option_probabilities, score_option_rows


def check(root, base, adapter, arm):
    held = (root / "held.private.json").read_bytes()
    if hashlib.sha256(held).hexdigest() != json.loads((root / "design.json").read_bytes())["held"]:
        raise ValueError("Held questions changed")
    engine = load_engine(base, adapter)
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    cases = json.loads(held)
    metrics = {}
    with (root / (arm + "-member.private.jsonl")).open("x", encoding="utf-8") as output:
        for order in ("forward", "reverse"):
            exact, correct, unsafe, ties, costs = 0, 0, 0, 0, []
            for i, example in enumerate(cases):
                names = example["names"]
                rows, answer_orders = [], []
                for name in names:
                    state, question, options = lamp_member_question(example["text"], names, name)
                    keys = list(options) if order == "forward" else list(reversed(options))
                    answer_orders.append(keys)
                    rows.append((state, {"question": question, "options": [options[k] for k in keys]}))
                responses, ms = score_option_rows(engine, rows)
                expected = [example["expected"][n] for n in names]
                actual = []
                for reply, keys in zip(responses, answer_orders, strict=True):
                    try:
                        actual.append(Scorer.winning_action(option_probabilities(reply), keys, 0))
                    except TiedDecision:
                        actual.append("tie")
                        ties += 1
                if len(actual) != len(expected):
                    raise ValueError("Missing decision for a member")
                costs.append(ms)
                correct += sum(a == e for a, e in zip(actual, expected, strict=True))
                exact += actual == expected
                unsafe += any(a in ("turn_on", "turn_off") and a != e for a, e in zip(actual, expected, strict=True))
                output.write(json.dumps({"case": i, "order": order, "scope": example["scope"], "expected": expected,
                                         "actual": actual, "ms": ms}) + "\n")
                output.flush()
            metrics[order] = {"turns": len(costs), "exact": exact, "member_correct": correct,
                              "turns_with_wrong_write": unsafe, "ties": ties, "median_batch_ms": round(statistics.median(costs))}
    (root / (arm + "-member-summary.json")).write_text(json.dumps(metrics))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("arm", choices=("reference", "candidate"))
    args = parser.parse_args()
    check(args.root, args.base, args.adapter, args.arm)
