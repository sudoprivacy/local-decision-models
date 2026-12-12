"""Compare a proposed lamp group with its complement on complete synthetic room requests."""

import argparse
import json
import time
from pathlib import Path

from bench_home_independent_reviews import room, scorer_settings
from home_decision_provider import Scorer, TiedDecision


def partition_question(text, first, second, action, reverse):
    def plan(changed, kept):
        change = "打开" if action == "turn_on" else "关闭"
        return f"{change}【{'、'.join(changed)}】，保持【{'、'.join(kept)}】原来的开关状态。"

    options = {
        "first": plan(first, second),
        "second": plan(second, first),
        "none": "两种方案都不完整或不准确，或现在不用操作。",
    }
    if reverse:
        options = {"none": options["none"], "first": options["first"], "second": options["second"]}
    return {"员工原话": text}, "如果实际执行，只能选哪一份完整方案？逐一核对要动和要保留的灯。", options


def reviewed_members(scorer, text, action, proposed, lamps):
    other = [name for name in lamps if name not in proposed]
    if not proposed or not other or len(set(lamps)) != len(lamps) or not set(proposed) <= set(lamps):
        raise ValueError("expected two disjoint sets in the room inventory")
    first = partition_question(text, proposed, other, action, False)
    mirrored = partition_question(text, other, proposed, action, True)
    try:
        votes, _ = scorer.option_votes((first, mirrored), "default")
        left, right = votes
    except TiedDecision:
        return None
    if (left, right) == ("first", "second"):
        return list(proposed)
    if (left, right) == ("second", "first"):
        return other
    return None


def cases():
    a, b, c, d = "色温灯1", "色温灯2", "色温灯3", "色温灯4"
    return [
        ("两个灯带都打开，筒灯和射灯保持原样。", "turn_on", [a, c]),
        ("打开所有灯带", "turn_on", [a, c]),
        ("除了灯带，其他灯都关闭。", "turn_off", [b, d]),
        ("关闭所有灯", "turn_off", [a, b, c, d]),
        ("把筒灯和射灯打开，两条灯带别动。", "turn_on", [b, d]),
        ("两条灯带保持不动；我想让筒灯和射灯都关上。", "turn_off", [b, d]),
        ("筒灯、射灯都别动。请只关闭两条灯带。", "turn_off", [a, c]),
        ("灯带1和筒灯点亮，留下灯带2和射灯不动。", "turn_on", [a, b]),
        ("灯带1和筒灯不变，只开射灯和灯带2。", "turn_on", [c, d]),
        ("只关闭灯带1与射灯，筒灯和灯带2保持现在的状态。", "turn_off", [a, d]),
        ("把所有灯都打开，筒灯也要开。", "turn_on", [a, b, c, d]),
        ("打开除筒灯以外的灯。", "turn_on", [a, c, d]),
        ("帮我把所有灯带都关掉。", "turn_off", [a, c]),
        ("请教我怎样只开灯带，不影响筒灯和射灯？", None, []),
        ("灯带别开，筒灯和射灯也别动。", None, []),
        ("明晚开两条灯带，其他灯保持。", None, []),
        ("帮我把这句话翻成英文：只开筒灯和射灯。", None, []),
        ("先把两条灯带打开，再把窗帘关上。", None, []),
        ("点亮筒灯的同时把射灯关掉。", None, []),
        ("我还没选好开哪两盏，先别动。", None, []),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-model", "adapter", "purpose-adapter", "member-adapter", "bundle", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--row-id", required=True)
    args = parser.parse_args()
    settings = scorer_settings(args)
    settings.batch_independent_reviews = True
    scorer = Scorer(settings)
    scorer.ensure_loaded()
    with args.output.open("x", encoding="utf-8") as out:
        for reverse in (False, True):
            snapshot = room()
            if reverse:
                snapshot["devices"].reverse()
            lamps = {r["label"]: r["display_name"] for r in snapshot["devices"] if r["product_type"] == 3}
            for i, (text, expected_action, expected_members) in enumerate(cases()):
                result = scorer.observed_room(text, snapshot)
                assert result["executed"] is False
                action = result["action"]
                base = sorted(result.get("members", []))
                if result["target"] in lamps and action in ("turn_on", "turn_off"):
                    base = [result["target"]]
                picked = base
                extra = 0
                if (
                    result["target"] == "group"
                    and action in ("turn_on", "turn_off")
                    and 0 < len(base) < len(lamps)
                ):
                    proposed = [lamps[k] for k in base]
                    start = time.perf_counter()
                    voted = reviewed_members(scorer, text, action, proposed, list(lamps.values()))
                    extra = round((time.perf_counter() - start) * 1000)
                    picked = sorted(k for k, name in lamps.items() if name in (voted or ()))
                row = {
                    "case": i,
                    "reverse": reverse,
                    "expected": [expected_action, sorted(expected_members)],
                    "base": [action if base else None, base],
                    "reviewed": [action if picked else None, picked],
                    "review_ms": extra,
                    "target": result["target"],
                    "action": action,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
