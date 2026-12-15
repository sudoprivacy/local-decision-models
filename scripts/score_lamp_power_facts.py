"""Ask the decision head nine yes/no questions about the same untouched utterance."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from score_lamp_pair_power import outcome

GLOBAL = "员工是在委托现在执行本房间灯的开关，且整句的操作都能用这些灯的开关完整表达吗？"
LOCAL = {"on": "员工是否明确要求这盏灯现在处于开启状态？", "off": "员工是否明确要求这盏灯现在处于关闭状态？"}


def questions(text, names):
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("Expected four unique lamp names")
    state = {"员工原话": text, "房间内的灯": list(names)}
    yield state, GLOBAL
    for name in names:
        for prompt in LOCAL.values():
            yield {**state, "现在核对的灯": name}, prompt


def assemble(answers, require_execution=True):
    if len(answers) != 9 or any(a is None for a in answers):
        return None
    if require_execution and not answers[0]:
        return None
    plan = []
    for on, off in zip(answers[1::2], answers[2::2], strict=True):
        if on and off:
            return None
        plan.append("+" if on else "-" if off else ".")
    value = "".join(plan)
    return value if value != "...." else None


def score(engine, case):
    import time

    import torch
    from home_swift_plugin import serialize_home_state
    from home_target_score import option_probabilities
    from swift.infer_engine import RequestConfig

    requests = [
        {
            "messages": [{"role": "user", "content": serialize_home_state(state)}],
            "kinds": ["noul"],
            "questions": [prompt],
            "options": [["false", "true"]],
        }
        for state, prompt in questions(case["text"], case["names"])
    ]
    torch.cuda.synchronize()
    start = time.monotonic()
    result = engine.infer(requests, RequestConfig(stream=False), use_tqdm=False)
    torch.cuda.synchronize()
    ms = (time.monotonic() - start) * 1000
    answers = []
    for reply in result:
        p = option_probabilities(reply)
        if len(p) != 2 or not all(0 <= x <= 1 for x in p) or abs(sum(p) - 1) > 1e-4:
            raise ValueError("Invalid yes/no score")
        answers.append(None if p[0] == p[1] else p[1] > p[0])
    if len(answers) != len(requests):
        raise ValueError("Missing model scores")
    return answers, ms


def run(root, arm):
    from home_target_score import load_engine
    from swift.model.decision_head import maybe_load_trained_scoring_head

    data = (root / "held.private.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == json.loads((root / "design.json").read_bytes())["held"]
    adapter = Path("/fixture/adapter")
    if arm == "evaluate":
        manifest = json.loads((root / "training.json").read_bytes())
        adapter = root / manifest["checkpoint"]
        assert all(
            hashlib.sha256((adapter / name).read_bytes()).hexdigest() == digest
            for name, digest in manifest["candidate"].items()
        )
    engine = load_engine(Path("/cache-base/nf4"), adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("No matching scoring head")
    engine.template.truncation_strategy = "raise"
    engine.max_batch_size = 9
    groups = defaultdict(Counter)
    times = []
    errors = Counter()
    with (root / f"{arm}.facts.jsonl").open("x", encoding="utf8") as out:
        for i, case in enumerate(json.loads(data)):
            answers, ms = score(engine, case)
            for name, guarded in (("full", True), ("members", False)):
                plan = assemble(answers, guarded)
                kind = case["kind"] if case["want"] else "control"
                groups[f"{case['suite']}/{kind}/{name}"][outcome(case, plan)] += 1
            errors["global_wrong"] += answers[0] != bool(case["want"])
            errors["conflict"] += any(a and b for a, b in zip(answers[1::2], answers[2::2]))
            times.append(ms)
            out.write(json.dumps(dict(i=i, answers=answers, ms=ms)) + "\n")
            out.flush()
    metrics = dict(arm=arm, groups=groups, errors=errors, median_ms=round(median(times), 1), cases=len(times))
    (root / f"{arm}.summary.json").write_text(json.dumps(metrics))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["reference", "evaluate"])
    parser.add_argument("--root", type=Path, default=Path("/job"))
    args = parser.parse_args()
    run(args.root, args.arm)
