"""Compare complete two-device proposals without connecting an evaluator to a gateway."""

import hashlib
import json
from pathlib import Path
from statistics import median
import sys

from home_decision_provider import Scorer, TiedDecision
from home_target_score import load_engine, option_probabilities, score_option_rows
from probe_lamp_field_pair import assemble, specifications


def compare(root, base, adapter, arm):
    held = (root / "held.private.json").read_bytes()
    if hashlib.sha256(held).hexdigest() != json.loads((root / "design.json").read_bytes())["held"]:
        raise ValueError("Held cases changed")
    engine = load_engine(base, adapter)
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    summaries = {}
    with (root / (arm + "-plans.private.jsonl")).open("x", encoding="utf8") as out:
        for index, entry in enumerate(json.loads(held)):
            specs = specifications(entry["text"], entry["room"])
            rows, keys = [], []
            for reverse in (False, True):
                for field in ("scope", "pair", "power", "value"):
                    if not specs:
                        continue
                    state, question, options = specs[field]
                    order = list(reversed(options)) if reverse else list(options)
                    rows.append((state, dict(question=question, options=[options[k] for k in order])))
                    keys.append((field, order))
            votes = [{}, {}]
            took = 0
            if rows:
                replies, took = score_option_rows(engine, rows)
                for i, ((field, order), reply) in enumerate(zip(keys, replies, strict=True)):
                    probs = option_probabilities(reply)
                    try:
                        votes[i // 4][field] = Scorer.winning_action(probs, order, 0)
                    except TiedDecision:
                        pass
            forward, reverse = (assemble(v, "joint") for v in votes)
            plan = forward if forward == reverse else None
            expected = entry["expected"]
            metrics = summaries.setdefault(entry["suite"], dict(requests=0, correct_plans=0, controls=0,
                                                                 false_plans=0, wrong_plans=0, ms=[]))
            if expected is None:
                metrics["controls"] += 1
                metrics["false_plans"] += plan is not None
            else:
                metrics["requests"] += 1
                metrics["correct_plans"] += plan == expected
                metrics["wrong_plans"] += plan is not None and plan != expected
            metrics["ms"].append(took)
            out.write(json.dumps(dict(index=index, expected=expected, forward=forward, reverse=reverse,
                                      plan=plan, votes=votes, ms=took), ensure_ascii=False) + "\n")
            out.flush()
    for metrics in summaries.values():
        metrics["median_ms"] = round(median(metrics.pop("ms")), 1)
    (root / (arm + "-metrics.json")).write_text(json.dumps(summaries))
    print(arm, summaries, flush=True)


if __name__ == "__main__":
    compare(Path("/job"), Path("/work/model"), Path("/fixture/adapter"), sys.argv[1])
