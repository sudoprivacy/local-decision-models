"""Run the same frozen utterances with both device orders in an isolated decision process."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from home_target_score import digest
from joint_lamp_decision import ballot, decision, model_request
from score_lamp_pair_power import outcome


def main(root, parent, arm):
    import torch
    import home_joint_swift_plugin as joint
    from home_target_score import load_engine
    from swift.infer_engine import RequestConfig
    from swift.model.decision_head import maybe_load_trained_scoring_head

    design = json.loads((root / "design.json").read_bytes())
    source = root / "held.private.json"
    if digest(source) != design["held"]:
        raise ValueError("Changed evaluation corpus")
    origin = parent if arm == "before" else root
    manifest = json.loads((origin / "training.json").read_bytes())
    adapter = origin / manifest["checkpoint"]
    if any(digest(adapter / name) != expected for name, expected in manifest["candidate"].items()):
        raise ValueError("Checkpoint changed")
    engine = load_engine(parent / "nf4", adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not isinstance(engine.template, joint.JointTemplate) or engine.template.task_type != "decision":
        raise ValueError("Expected the joint decision template")
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Scoring head missing")
    engine.template.truncation_strategy = "raise"
    cfg = RequestConfig(stream=False)
    groups, timings = defaultdict(Counter), defaultdict(list)
    with (root / f"{arm}.private.jsonl").open("x", encoding="utf8") as out:
        for i, case in enumerate(json.loads(source.read_bytes())):
            result = []
            names = case["names"]
            for order in (names, names[::-1]):
                req = model_request(ballot(case["text"], order))
                torch.cuda.synchronize()
                start = time.monotonic()
                replies = engine.infer([req], cfg, use_tqdm=False)
                torch.cuda.synchronize()
                elapsed = (time.monotonic() - start) * 1000
                reply, = replies
                if isinstance(reply, Exception):
                    raise reply
                scope, members, plan = decision(reply.choices[0].message.content, order)
                if order != names:
                    members = members[::-1] if members else None
                    plan = plan[::-1] if plan else None
                result.append(dict(scope=scope, members=members, plan=plan, ms=round(elapsed, 2)))
                timings[case["suite"]].append(elapsed)
            key = f"{case['suite']}/{case['kind'] if case['want'] else 'control'}"
            group = groups[key]
            group["cases"] += 1
            first, other = result
            group["scope_binary_correct"] += (first["scope"] == 0) == bool(case["want"])
            group["members_exact"] += bool(case["want"]) and first["members"] == case["want"]
            group["order_changes"] += first["plan"] != other["plan"]
            same = first["plan"] if first["plan"] == other["plan"] else None
            for k, v in (("first", first["plan"]), ("reverse", other["plan"]), ("stable", same)):
                group[f"{k}_{outcome(case, v)}"] += 1
            out.write(json.dumps(dict(i=i, original=first, reversed=other)) + "\n")
            out.flush()
    report = dict(arm=arm, groups=groups, single_median_ms={k: round(median(v), 1) for k, v in timings.items()})
    (root / f"{arm}.summary.json").write_text(json.dumps(report))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("before", "after"))
    p.add_argument("--root", type=Path, default=Path("/job"))
    p.add_argument("--parent", type=Path, default=Path("/previous"))
    opts = p.parse_args()
    main(opts.root, opts.parent, opts.arm)
