"""Compare employee two-lamp proposals and per-device proposals using one whole-request reviewer."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_lamp_member_setting import outcomes
from home_lamp_member_setting import assemble_member_plan
from review_joint_lamp_proposals import agree, decide


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def review(root):
    from home_target_score import load_engine

    fresh = json.loads((root / "held.private.json").read_bytes())
    archive = json.loads((root / "archive.private.json").read_bytes())
    candidates = lines(root / "candidate-plans.private.jsonl")
    previous = lines(root / "old-plans.private.jsonl")
    purposes = lines(root / "old-purpose.private.jsonl")
    design = json.loads((root / "review-design.json").read_bytes())
    for name, digest in design.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen input changed: {name}")
    if len(archive) != len(previous) or len(archive) != len(purposes):
        raise ValueError("Archive comparison is incomplete")
    engine = load_engine(Path("/work/model"), Path("/fixture/adapter"))
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    totals = defaultdict(Counter)
    with (root / "checked.private.jsonl").open("x", encoding="utf8") as out:
        for i, (case, res) in enumerate(zip(fresh + archive, candidates, strict=True)):
            if res["index"] != i:
                raise ValueError("Member predictions out of order")
            new = [assemble_member_plan(v) for v in res["votes"].values()]
            all_plans = list(new)
            eligible = True
            if i >= len(fresh):
                j = i - len(fresh)
                row = previous[j]
                if row["index"] != j or row["expected"] != case["expected"] or purposes[j]["index"] != j:
                    raise ValueError("Archive trace out of order")
                all_plans += [row["forward"], row["reverse"]]
                eligible = purposes[j]["purpose"] == "operate"
            unique = []
            for plan in all_plans:
                if plan and plan not in unique:
                    unique.append(plan)
            votes, ms = decide(engine, case, unique)
            accepted = [p for p, v in zip(unique, votes, strict=True) if v == [0, 0]]
            member_only = agree([p for p in accepted if p in new])
            combined = agree(accepted) if eligible else None
            for name, plan in (("reviewed_members", member_only), ("combined", combined)):
                key = case.get("suite", "fresh") + "_" + name
                totals[key].update(outcomes(plan, case["expected"], partial_labels=i >= len(fresh)))
                if i < len(fresh):
                    totals["fresh_" + case["kind"] + "_" + name].update(outcomes(
                        plan, case["expected"], partial_labels=False))
            out.write(json.dumps(dict(index=i, members=member_only, combined=combined, ms=ms),
                                 ensure_ascii=False) + "\n")
            out.flush()
    (root / "checked-metrics.json").write_text(json.dumps(totals))
    return totals


if __name__ == "__main__":
    print(json.dumps(review(Path("/job"))), flush=True)
