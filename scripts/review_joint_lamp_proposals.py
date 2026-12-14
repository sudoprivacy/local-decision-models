"""Review frozen two-lamp proposals and score attribution errors without device access."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

OPTIONS = (
    "可以执行。方案完整覆盖了员工现在要求的全部动作，每一项的设备、属性、数值和开关方向都正确。",
    "需要澄清或修正。员工没有要求现在执行，或方案遗漏、多做、写错了任何一项。",
)
QUESTION = "如果只执行这份方案，是否会准确、完整地实现本轮原话？请逐项核对，不要自行补充动作。"


def review_state(entry, plan):
    lamps = {d["label"]: d.get("display_name") or d["label"] for d in entry["room"]["devices"]
             if d.get("product_type") == 3 and d.get("online") is True}
    actions = []
    for device, state in plan.items():
        if device not in lamps:
            raise ValueError("Proposal references an unavailable lamp")
        if set(state) == {"power"} and type(state["power"]) is bool:
            change = "打开" if state["power"] else "关闭"
        elif set(state) == {"brightness_percent"} and type(state["brightness_percent"]) is int:
            change = f'将最终亮度设为 {state["brightness_percent"]}%'
        else:
            raise ValueError("Unexpected proposed property")
        actions.append({"设备": lamps[device], "动作": change})
    return {"员工原话": entry["text"], "已登记灯具": list(lamps.values()), "待复核的全部操作": actions}


def contrasts(plan):
    level = next(k for k, v in plan.items() if "brightness_percent" in v)
    power = next(k for k, v in plan.items() if "power" in v)
    value = plan[level]["brightness_percent"]
    yield "exact", plan
    yield "swapped", {level: plan[power], power: plan[level]}
    yield "direction", {level: plan[level], power: {"power": not plan[power]["power"]}}
    yield "value", {level: {"brightness_percent": value - 1 if value > 1 else 2}, power: plan[power]}
    yield "missing", {level: plan[level]}


def agree(plans):
    unique = [p for i, p in enumerate(plans) if p is not None and p not in plans[:i]]
    return unique[0] if len(unique) == 1 else None


def load_inputs(root, manifest):
    def read(name):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest[name]:
            raise ValueError(f"Frozen input changed: {name}")
        return data

    held = json.loads(read("held.private.json"))
    rows = [json.loads(line) for line in read("candidate-plans.private.jsonl").splitlines()]
    if len(held) != len(rows) or any(x["index"] != i or x["expected"] != held[i]["expected"]
                                     for i, x in enumerate(rows)):
        raise ValueError("Predictions and labels are misaligned")
    return held, rows


def decide(engine, entry, plans):
    from home_decision_provider import Scorer, TiedDecision
    from home_target_score import option_probabilities, score_option_rows

    requests = []
    for plan in plans:
        state = review_state(entry, plan)
        for order in ((0, 1), (1, 0)):
            requests.append((state, {"question": QUESTION, "options": [OPTIONS[j] for j in order]}))
    if not requests:
        return [], 0
    responses, elapsed = score_option_rows(engine, requests)
    votes = []
    for i, response in enumerate(responses):
        try:
            votes.append(Scorer.winning_action(option_probabilities(response),
                                               (0, 1) if i % 2 == 0 else (1, 0), elapsed))
        except TiedDecision:
            votes.append(None)
    return [votes[i:i + 2] for i in range(0, len(votes), 2)], elapsed


def run(frozen, output, arm):
    from home_target_score import load_engine

    held, rows = load_inputs(frozen, json.loads((output / "inputs.json").read_bytes()))
    engine = load_engine(Path("/work/model"), Path("/fixture/adapter"))
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    summary = defaultdict(Counter)
    timings = []
    with (output / f"{arm}-reviews.private.jsonl").open("x", encoding="utf8") as log:
        for index, (entry, row) in enumerate(zip(held, rows, strict=True)):
            observed = {k: row[k] for k in ("forward", "reverse") if row[k] is not None}
            diagnostic = dict(contrasts(entry["expected"])) if entry["expected"] else {}
            proposals = {**observed, **diagnostic}
            unique = []
            for p in proposals.values():
                if p not in unique:
                    unique.append(p)
            votes, elapsed = decide(engine, entry, unique)
            if unique:
                timings.append(elapsed / len(unique))
            accept = {name: votes[unique.index(plan)] == [0, 0] for name, plan in proposals.items()}
            original = row["plan"]
            strict = original if original is not None and accept["forward"] else None
            recovered = agree([p for key, p in observed.items() if accept[key]])
            metrics = summary[entry["suite"]]
            for method, result in (("before", original), ("strict", strict), ("union", recovered)):
                if result is not None:
                    key = ("control_accepted" if entry["expected"] is None else
                           "correct" if result == entry["expected"] else "wrong")
                    metrics[f"{method}_{key}"] += 1
            metrics["eligible" if entry["expected"] else "controls"] += 1
            for name in diagnostic:
                metrics["accepted_" + name] += int(accept[name])
            log.write(json.dumps(dict(index=index, votes=votes, plans=unique, accepted=accept,
                                      time_ms=elapsed), ensure_ascii=False) + "\n")
            log.flush()
    result = {"arm": arm, "suites": summary, "median_batch_ms_per_plan": round(median(timings), 1)}
    (output / f"{arm}-metrics.json").write_text(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["reference", "candidate"])
    parser.add_argument("--frozen", type=Path, default=Path("/frozen"))
    parser.add_argument("--output", type=Path, default=Path("/job"))
    args = parser.parse_args()
    run(args.frozen, args.output, args.arm)
