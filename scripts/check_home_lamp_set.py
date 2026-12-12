"""Replay two model-only lamp selection designs and the current room selector."""

import argparse
import json
import time
from pathlib import Path

from bench_home_independent_reviews import room, scorer_settings
from check_lamp_partition_review import cases
from home_decision_provider import Scorer, TiedDecision
from home_lamp_set import decision_from_votes, decision_questions, reversed_options


def fresh_cases():
    a, b, c, d = (f"色温灯{i}" for i in range(1, 5))
    return [
        ("保留阅读灯和吊灯现在的样子，麻烦把两盏壁灯点亮。", "turn_on", [a, c]),
        ("阅读灯跟吊灯熄掉就好，两盏壁灯照旧。", "turn_off", [b, d]),
        ("除了壁灯2，都帮我打开。", "turn_on", [a, b, d]),
        ("除了阅读灯外都关掉。", "turn_off", [a, c, d]),
        ("请把壁灯1、阅读灯打开，另外两盏维持原状。", "turn_on", [a, b]),
        ("阅读灯和壁灯2留着，关掉没点名的灯。", "turn_off", [a, d]),
        ("把房间的照明全部打开。", "turn_on", [a, b, c, d]),
        ("把房内灯都熄灭。", "turn_off", [a, b, c, d]),
        ("我在写说明书，怎么只关掉两盏壁灯？", None, []),
        ("还不确定动哪盏，就先这样。", None, []),
        ("把第一道帘子合上，同时点亮这两盏壁灯。", None, []),
        ("如果人离开，自动把阅读灯和吊灯关掉。", None, []),
        ("把壁灯1熄掉，接着给吊灯通电。", None, []),
        ("我想把两盏壁灯调亮一格，开关都照旧。", None, []),
        ("现在查一下这些灯都是什么状态。", None, []),
        ("你没有得到我的确认以前别关吊灯或阅读灯。", None, []),
    ]


def votes_for(scorer, specs, reverse):
    rows = [reversed_options(spec) for spec in specs] if reverse else specs
    try:
        answers, _ = scorer.option_votes(rows, "default")
        return list(answers)
    except TiedDecision:
        return [None] * len(rows)


def direct(scorer, text, lights, strategy, reverse):
    specs = decision_questions(text, lights, strategy)
    return decision_from_votes(strategy, lights, votes_for(scorer, specs, reverse))


def both_orders(scorer, text, lights, strategy):
    questions = decision_questions(text, lights, strategy)
    # Validate agreement on the action and complete membership, independent of option order.
    batch = questions + [reversed_options(q) for q in questions]
    votes = votes_for(scorer, batch, False)
    n = len(questions)
    return [decision_from_votes(strategy, lights, order) for order in (votes[:n], votes[n:])]


def baseline(scorer, text, snapshot, lights):
    result = scorer.observed_room(text, snapshot)
    assert result["executed"] is False
    if result["action"] not in ("turn_on", "turn_off"):
        return None, []
    target = result["target"]
    members = [target] if target in lights else sorted(result.get("members", []))
    return (result["action"], members) if members else (None, [])


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, round((time.perf_counter() - start) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-model", "adapter", "purpose-adapter", "member-adapter", "bundle", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--row-id", required=True)
    parser.add_argument("--compare-batches", action="store_true")
    args = parser.parse_args()
    settings = scorer_settings(args)
    settings.batch_independent_reviews = True
    scorer = Scorer(settings)
    scorer.ensure_loaded()
    with args.output.open("x", encoding="utf-8") as out:
        for family, examples in (("original", cases()), ("fresh", fresh_cases())):
            for reversed_inventory in (False, True):
                snapshot = room()
                lamps = [r for r in snapshot["devices"] if r["product_type"] == 3]
                if family == "fresh":
                    for item, name in zip(lamps, ("壁灯1", "阅读灯", "壁灯2", "吊灯"), strict=True):
                        item["display_name"] = name
                        item.pop("demo_lamp", None)
                if reversed_inventory:
                    snapshot["devices"].reverse()
                lights = {r["label"]: r["display_name"] for r in snapshot["devices"] if r["product_type"] == 3}
                for i, (text, action, members) in enumerate(examples):
                    expected = (action, sorted(members))
                    row = {"family": family, "case": i, "reverse": reversed_inventory, "expected": expected}
                    row["base"] = timed(baseline, scorer, text, snapshot, lights)
                    for strategy in ("set", "member"):
                        if args.compare_batches and i % 2 == 0:
                            row[strategy + "_batched"] = timed(both_orders, scorer, text, lights, strategy)
                        row[strategy] = [
                            timed(direct, scorer, text, lights, strategy, reverse)
                            for reverse in (False, True)
                        ]
                        if args.compare_batches and i % 2:
                            row[strategy + "_batched"] = timed(both_orders, scorer, text, lights, strategy)
                    out.write(json.dumps(row) + "\n")
                    out.flush()


if __name__ == "__main__":
    main()
