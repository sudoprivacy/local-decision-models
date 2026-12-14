"""Test selection of the scheduling operation separately from choosing a calendar instant."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def tool_question(case):
    state = {"员工原话": case["text"], "可用场景": [s["name"] for s in case["scenes"]]}
    options = {
        "create": "新增任务：到未来的一个指定时刻，运行已登记场景一次。",
        "update": "检索并修改原任务：更改原来已安排的时间或内容。",
        "cancel": "取消或暂缓安排，或明确要求不要执行。",
        "recurring": "安排反复执行，或等条件发生再运行。",
        "reminder": "到点通知人，届时由人决定怎么办。",
        "other": "未委托办理以上业务，如现在执行、提问、代写或引用。",
    }
    return state, "用户这句话想办理哪项业务？按整句的要求选择。", options


def evaluate(scorer, cases, output):
    from provider import TiedDecision

    with output.open("x", encoding="utf8", buffering=1) as log:
        for case in cases:
            state, question, options = tool_question(case)
            row = {"id": case["id"]}
            for key, choices in (("forward", options), ("reverse", dict(reversed(options.items())))):
                try:
                    votes, elapsed = scorer.option_votes([(state, question, choices)], "default")
                    row[key] = {"action": next(votes), "ms": elapsed}
                except TiedDecision:
                    row[key] = {"action": "abstain"}
            log.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--cases-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.cases.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.cases_sha256:
        raise ValueError("frozen fixture digest differs")
    from provider import Scorer

    config = SimpleNamespace(
        base_model=Path("/work/model"), adapter=Path("/fixture/adapter"), bundle=Path("/fixture/bundle"),
        row_id="original-null-0-0-0", demo_database=args.output.parent / "synthetic.sqlite",
        purpose_adapter=Path("/fixture/curtain-intent"), member_adapter=Path("/fixture/lamp-members"),
        scene_intent_adapter=Path("/fixture/scene-intent"), prefill_graph=True, expand_nf4=True,
        choice_readout=True, last_token_readout=True,
    )
    evaluate(Scorer(config), json.loads(raw)["cases"], args.output)


if __name__ == "__main__":
    main()
