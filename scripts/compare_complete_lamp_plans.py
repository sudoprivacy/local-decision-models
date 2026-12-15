"""Compare complete four-lamp proposals against the original request in a scoring-only job."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from compare_lamp_pair_layouts import best_room_plan, cases, room_log_scores, score_layout
from lamp_pair_power import STATES
from score_lamp_pair_power import outcome


def proposals(scores, limit=4):
    """Reserve a separate abstention choice and omit ties spanning the cutoff."""
    totals = room_log_scores(scores)
    plans = sorted((p for p in totals if p not in ("outside", "....")), key=totals.get, reverse=True)
    threshold = totals[plans[limit]]
    return [p for p in plans[:limit] if totals[p] > threshold]


def verification_question(text, names, plans):
    options = []
    for plan in plans:
        if plan is None:
            options.append("不提交任何方案：员工没有要求立即操作，或所列方案都不能完整符合原话。")
        else:
            options.append("，".join(f"{name}{STATES[goal]}" for name, goal in zip(names, plan, strict=True)))
    return (
        {"员工原话": text, "本房间灯具": names},
        {"kind": "choice", "question": "哪一整套操作严格符合员工现在的委托？所有应改变和应保持的灯都要吻合。",
         "options": options},
    )


def rescore(engine, case, candidates):
    from home_target_score import option_probabilities, score_option_rows
    from score_lamp_pair_power import winner

    if not candidates:
        return None, None, 0.0
    choices = sorted(candidates) + [None]
    orders = [choices, list(reversed(choices))]
    inputs = [verification_question(case["text"], case["names"], order) for order in orders]
    replies, elapsed = score_option_rows(engine, inputs)
    selected = []
    for order, reply in zip(orders, replies, strict=True):
        # Map a winning index to its plan, so abstention is a genuine model option.
        idx = winner(list(range(len(order))), option_probabilities(reply))
        selected.append(order[idx] if idx is not None else None)
    return selected[0], selected[1], elapsed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(job, archive):
    from home_target_score import load_engine
    from swift.model.decision_head import maybe_load_trained_scoring_head

    design = json.loads((job / "design.json").read_bytes())
    fresh = job / "new.private.json"
    previous = archive / "layouts126-evaluate.jsonl"
    if digest(fresh) != design["new"] or digest(previous) != design["layouts"]:
        raise ValueError("Frozen inputs changed")
    original = cases(archive)
    corpus_digest = hashlib.sha256(json.dumps(original, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if corpus_digest != design["corpus"]:
        raise ValueError("Archived cases do not match frozen corpus")
    held = json.loads(fresh.read_bytes())
    manifest = json.loads((archive / "training.json").read_bytes())
    adapter = archive / manifest["checkpoint"]
    if not all(digest(adapter / name) == expected for name, expected in manifest["candidate"].items()):
        raise ValueError("Candidate adapter changed")
    engine = load_engine(archive / "nf4", adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Missing decision head")
    engine.max_batch_size = 6
    engine.template.truncation_strategy = "raise"

    frozen = [json.loads(line) for line in previous.read_text().splitlines()]
    if [r["i"] for r in frozen] != list(range(len(original))):
        raise ValueError("Archived score rows incomplete")
    groups = defaultdict(Counter)
    timings = defaultdict(list)
    with (job / "plans.private.jsonl").open("x", encoding="utf8") as output:
        for i, case in enumerate(original + held):
            archived = i < len(original)
            suite = "archived" if archived else "fresh"
            layout = frozen[i]["layouts"]["00"] if archived else score_layout(engine, case, 0, 0)
            candidates = proposals(layout["scores"])
            forward, reverse, ms = rescore(engine, case, candidates)
            stable = forward if forward == reverse else None
            baseline = best_room_plan(layout["scores"])
            group = groups[f"{suite}/{case['kind'] if case['want'] else 'control'}"]
            group["cases"] += 1
            if case["want"] is not None:
                group["exact_in_shortlist"] += case["want"] in candidates
            group["order_changed"] += forward != reverse
            for tag, plan in (("baseline", baseline), ("forward", forward), ("reverse", reverse), ("stable", stable)):
                group[f"{tag}_{outcome(case, plan)}"] += 1
            timings[f"{suite}_verify_ms"].append(ms)
            if not archived:
                timings["fresh_combined_ms"].append(layout["ms"] + ms)
            output.write(json.dumps(dict(i=i, candidates=candidates, baseline=baseline, forward=forward,
                                         reverse=reverse, first_ms=layout["ms"], verify_ms=ms)) + "\n")
            output.flush()
    report = dict(groups=groups, median_ms={k: round(median(v), 1) for k, v in timings.items()},
                  cases=len(original) + len(held))
    (job / "summary.json").write_text(json.dumps(report), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=Path("/job"))
    parser.add_argument("--archive", type=Path, default=Path("/previous"))
    args = parser.parse_args()
    run(args.job, args.archive)
