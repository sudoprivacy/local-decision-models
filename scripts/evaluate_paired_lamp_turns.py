"""Offline only. Score complete lamp plans in both orders, retaining the original punctuation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from family_context import with_family_context
from joint_lamp_decision import ballot, decision, model_request


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_questions(text, names):
    return [model_request(with_family_context(ballot(text, order), order, "state"))
            for order in (names, names[::-1])]


def score_views(names, contents):
    """Map predictions to the original device order before comparing any labels."""
    if len(contents) != 2:
        raise ValueError("Both inventory orders are required")
    outputs = []
    for reverse, content in enumerate(contents):
        scope, members, plan = decision(content, names[::-1] if reverse else names)
        if reverse:
            members = members[::-1] if members else None
            plan = plan[::-1] if plan else None
        outputs.append({"scope": scope, "members": members, "plan": plan})
    plans = [view["plan"] for view in outputs]
    return {"views": outputs, "stable": plans[0] if plans[0] == plans[1] else None,
            "order_changed": plans[0] != plans[1]}


def classify(want, got):
    if want is None:
        return "control" if got is None else "false_positive"
    if got is None:
        return "miss"
    return "exact" if want == got else "wrong"


def pair_counts(rows, results):
    if not rows or len(rows) % 2 or len(rows) != len(results):
        raise ValueError("Incomplete punctuation pairs")
    counts = Counter()
    for a, b, first, second in zip(rows[::2], rows[1::2], results[::2], results[1::2], strict=True):
        if (a["text"] + "。" != b["text"] or a["names"] != b["names"] or a["want"] != b["want"]
                or a.get("scope") != b.get("scope")):
            raise ValueError("Unmatched punctuation pair")
        left, right = first["stable"], second["stable"]
        counts["different"] += left != right
        if a["want"] is None:
            counts["passive_pairs"] += 1
            counts["either_false_positive"] += left is not None or right is not None
        else:
            counts["active_pairs"] += 1
            counts["both_exact"] += left == right == a["want"]
            counts["plain_exact"] += left == a["want"]
            counts["period_exact"] += right == a["want"]
    return dict(counts)


def run(root, parent, base, arm, expected, *, references=False):
    import torch
    import home_joint_swift_plugin as joint
    from home_joint_choice_readout import enable_joint_choice_readout
    from home_prefill_graph import enable_prefill_graph
    from home_target_score import load_engine
    from swift.infer_engine import RequestConfig
    from swift.model.decision_head import maybe_load_trained_scoring_head

    path = root / "replay.private.json"
    if sha(path) != expected:
        raise ValueError("Unexpected evaluation inputs")
    cases = json.loads(path.read_bytes())
    meta = json.loads((parent / "training.json").read_bytes())
    adapter = parent / meta["checkpoint"]
    required = {"adapter_config.json", "scoring_head.safetensors", "adapter_model.safetensors"}
    if set(meta["candidate"]) != required or any(sha(adapter / key) != meta["candidate"][key] for key in required):
        raise ValueError("Checkpoint mismatch")
    engine = load_engine(base, adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Missing scoring head")
    enable_prefill_graph(engine.model)
    enable_joint_choice_readout(engine.model)
    engine.template.truncation_strategy = "raise"
    engine.max_batch_size = 2
    cfg = RequestConfig(stream=False)

    def predict(text, names):
        if references:
            import lamp_reference_partitions
            questions = lamp_reference_partitions.paired_questions(text, names)
        else:
            questions = paired_questions(text, names)
        torch.cuda.synchronize()
        start = perf_counter()
        answers = engine.infer(questions, cfg, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = round((perf_counter() - start) * 1000, 2)
        for answer in answers:
            if isinstance(answer, Exception):
                raise answer
        contents = [a.choices[0].message.content for a in answers]
        result = (lamp_reference_partitions.score_views(text, names, contents)
                  if references else score_views(names, contents))
        return {**result, "ms": elapsed}

    predict("现在有哪些照明设备", ["主照明", "地脚灯", "副照明", "灯槽"])
    summary = {}
    for key, items in cases.items():
        rows = []
        with (root / f"{arm}-{key}.private.jsonl").open("x", encoding="utf8", buffering=1) as out:
            for i, item in enumerate(items):
                result = predict(item["text"], item["names"])
                rows.append(result)
                print(json.dumps(dict(i=i, **result)), file=out)
                if (i + 1) % 50 == 0:
                    print(arm, key, i + 1, flush=True)
        counts = Counter(classify(x["want"], y["stable"]) for x, y in zip(items, rows, strict=True))
        summary[key] = dict(counts, order_changes=sum(x["order_changed"] for x in rows),
                            median_ms=round(median(x["ms"] for x in rows), 2))
        if key.endswith("_pairs"):
            summary[key]["pairs"] = pair_counts(items, rows)
        print(arm, key, summary[key], flush=True)
    with (root / f"{arm}.summary.json").open("x") as f:
        json.dump({"checkpoint": meta["candidate"], "corpus": expected, "scores": summary,
                   "references": references}, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("before", "after"))
    parser.add_argument("expected")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--references", action="store_true", help="Score distinct referenced sets and the remainder")
    args = parser.parse_args()
    run(args.root, args.parent, args.base, args.arm, args.expected, references=args.references)
