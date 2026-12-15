"""Rescore untouched model proposals after training only the whole-plan verifier."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from compare_complete_lamp_plans import digest, rescore
from score_lamp_pair_power import outcome


def run(root, parent):
    from home_target_score import load_engine
    from swift.model.decision_head import maybe_load_trained_scoring_head

    design = json.loads((root / "design.json").read_bytes())
    held, inputs = root / "held.private.json", root / "fixed-plans.private.jsonl"
    if digest(held) != design["held"] or digest(inputs) != design["fixed"]:
        raise ValueError("Changed held questions or first-stage proposals")
    training = json.loads((root / "training.json").read_bytes())
    adapter = root / training["checkpoint"]
    if not all(digest(adapter / k) == v for k, v in training["candidate"].items()):
        raise ValueError("Verifier checkpoint changed")
    engine = load_engine(parent / "nf4", adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Verifier has no decision head")
    engine.max_batch_size = 2
    engine.template.truncation_strategy = "raise"
    groups = defaultdict(Counter)
    timings = defaultdict(list)
    corpus = json.loads(held.read_bytes())
    with inputs.open(encoding="utf8") as proposals, (root / "after.private.jsonl").open("x") as out:
        for i, (line, case) in enumerate(zip(proposals, corpus, strict=True)):
            before = json.loads(line)
            if i != before["i"]:
                raise ValueError("Misaligned source proposal")
            forward, reverse, ms = rescore(engine, case, before["candidates"])
            mode = case["kind"] if case["want"] else "control"
            suite = case["suite"]
            group = groups[f"{suite}/{mode}"]
            group["cases"] += 1
            for prefix, f, r in (("before", before["forward"], before["reverse"]), ("after", forward, reverse)):
                group[prefix + "_changed_order"] += f != r
                for name, plan in (("forward", f), ("reverse", r), ("stable", f if f == r else None)):
                    group[f"{prefix}_{name}_{outcome(case, plan)}"] += 1
            timings[suite].append(ms)
            out.write(json.dumps(dict(i=i, forward=forward, reverse=reverse, ms=ms)) + "\n")
            out.flush()
    summary = dict(groups=groups, verifier_median_ms={k: round(median(v), 1) for k, v in timings.items()})
    (root / "after.summary.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, default=Path("/job"))
    p.add_argument("--previous", type=Path, default=Path("/previous"))
    args = p.parse_args()
    run(args.job, args.previous)
