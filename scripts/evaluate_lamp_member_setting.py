"""Score every registered lamp from an unmodified utterance in an isolated DGX worker."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from home_lamp_member_setting import assemble_member_plan, member_questions


def judge(engine, case):
    from home_decision_provider import Scorer, TiedDecision
    from home_target_score import option_probabilities, score_option_rows

    specs = member_questions(case["text"], case["room"])
    questions, keys = [], []
    for reverse in (False, True):
        for label, state, prompt, choices in specs:
            order = list(reversed(choices)) if reverse else list(choices)
            questions.append((state, {"question": prompt, "options": [choices[v] for v in order]}))
            keys.append((reverse, label, order))
    votes = {False: {}, True: {}}
    if not questions:
        return None, votes, 0
    replies, elapsed = score_option_rows(engine, questions)
    for (reverse, label, order), reply in zip(keys, replies, strict=True):
        try:
            votes[reverse][label] = Scorer.winning_action(option_probabilities(reply), order, 0)
        except TiedDecision:
            votes[reverse][label] = None
    forward, backward = (assemble_member_plan(votes[rev]) for rev in (False, True))
    return (forward if forward == backward else None), votes, elapsed


def outcomes(plan, expected, *, partial_labels):
    if expected is None:
        if not plan:
            return ["no_plan"]
        if partial_labels:
            return ["single_on_control" if len(plan) == 1 else "multiple_on_control"]
        return ["unwanted_plan"]
    if plan is None:
        return ["abstained"]
    if plan == expected:
        return ["correct"]
    flags = ["wrong"]
    if set(plan) - set(expected):
        flags.append("extra_lamp")
    if set(expected) - set(plan):
        flags.append("missing_lamp")
    if any(plan[k] != expected[k] for k in plan.keys() & expected.keys()):
        flags.append("wrong_setting")
    return flags


def run(root, arm):
    from home_target_score import load_engine

    archive_hash = "e67884bd9c7bb2286faac69faf3d40128279bc76bd8ac27784d363cbfe043116"
    files = (("new", "held.private.json", json.loads((root / "design.json").read_text())["held"]),
             ("archived", "archive.private.json", archive_hash))
    suites = []
    for origin, name, digest in files:
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Evaluation file changed")
        suites.extend((origin, row) for row in json.loads(data))
    engine = load_engine(Path("/work/model"), Path("/fixture/adapter"))
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    scores, categories, times = defaultdict(Counter), defaultdict(Counter), []
    with (root / f"{arm}-plans.private.jsonl").open("x", encoding="utf8") as out:
        for index, (origin, case) in enumerate(suites):
            plan, votes, elapsed = judge(engine, case)
            key = case.get("suite", origin)
            results = outcomes(plan, case["expected"], partial_labels=origin == "archived")
            scores[key].update(results)
            if "kind" in case:
                categories[case["kind"]].update(results)
            out.write(json.dumps(dict(index=index, plan=plan, votes=votes, ms=elapsed), ensure_ascii=False) + "\n")
            out.flush()
            times.append(elapsed)
    result = {"arm": arm, "suites": scores, "new_categories": categories, "median_ms": round(median(times), 1)}
    (root / f"{arm}-metrics.json").write_text(json.dumps(result))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["candidate", "reference"])
    args = parser.parse_args()
    run(Path("/job"), args.arm)
