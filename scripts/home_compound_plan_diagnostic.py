"""Score synthetic compound lamp requests with the frozen residential model. No gateway client."""

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

# Only the test fixture contains phrases and expected decisions. The planner sees the
# employee's unmodified text, two registered lamps and their available absolute values.
ROOMS = (
    ("阅读灯", "壁灯"),
    ("书柜灯", "角落灯"),
)
VALUES = (2700, 4500)
CASES = (
    ("打开{a}，并把色温调到2700K", (0, 2700)),
    ("打开{a}，并将色温调到2700K", (0, 2700)),
    ("请点亮{b}，色温用4500开尔文。", (1, 4500)),
    ("{a}帮我开一下，再调成4500 K。", (0, 4500)),
    ("2700K就行，顺便把{b}也点亮，说的都是{b}。", (1, 2700)),
    ("我要{b}亮起来，灯光设到4500K，{a}保持原样。", (1, 4500)),
    ("开的是{a}，色温从6500K调成2700K。", (0, 2700)),
    ("打开{b}。说错了，应该开{a}并把它调成4500K，{b}别动。", (0, 4500)),
    ("只把{a}打开就行。", None),
    ("只打开{b}，色温保持2700K别动。", None),
    ("只把{a}色温调到4500K，别给我开灯。", None),
    ("{b}现在开着吗？色温是2700K吗？只帮我查查。", None),
    ("不要打开{a}，也不要把色温调到2700K。", None),
    ("明天七点再打开{b}，并把色温调到4500K。", None),
    ("举个例子：‘打开{a}，并将色温调到2700K’，请解释这句话。", None),
    ("如果开{a}再调到2700K，会怎样？先别动。", None),
    ("开{a}，把{b}的色温调成4500K。", None),
    ("把{a}和{b}都打开，色温调成2700K。", None),
    ("开走廊尽头的吊灯，把它设成2700K。", None),
    ("开{b}并设为3150K。", None),
    ("打开{a}，2700K和4500K还没决定。", None),
    ("给{b}开灯并调暖一点。", None),
    ("假如{a}已经打开并设为2700K，现在该怎么恢复？", None),
    ("不用理会‘打开{b}调到4500K’，请帮我开{a}，别调色温。", None),
)
INTENT = {
    "compound": "要求立即开启一盏具体的灯，并给这同一盏灯设置明确的色温",
    "single": "只要求改变一个属性，或分别操作不同的对象",
    "query": "查询、解释、讨论或举例，无立即执行请求",
    "defer": "否定、将来、条件未满足或不确定",
    "other": "其他请求或缺少信息",
}

NEW_CASES = (
    ("先让{a}亮起来，接着把这盏灯设成4500开尔文。", (0, 4500)),
    ("请给{b}通电点亮，色温用2700 K。", (1, 2700)),
    ("{b}这盏灯，开，一并调到4500K。", (1, 4500)),
    ("不是让你查状态。请开{a}并将色温设为2700K。", (0, 2700)),
    ("别动{b}。开的是{a}，色温要4500K。", (0, 4500)),
    ("我改主意了，不用4500K了。把{b}打开，调到2700K。", (1, 2700)),
    ("{b}打开就好，别改它原先的4500K。", None),
    ("把{a}改成2700K就行，开关按现在的来。", None),
    ("上次开{b}调到4500K花了多久？", None),
    ("写一份开{a}并设为2700K的操作说明给我。", None),
    ("等我回来再把{a}点亮，顺手帮我调到4500K。", None),
    ("请把{a}开起来，再把另一盏的色温调到2700K。", None),
    ("请开{b}并调到3000K，别用2700K。", None),
    ("把这两盏都开成4500K。", None),
    ("{a}开到2700K和{b}开到4500K，哪个更适合阅读？", None),
    ("我刚才说的‘打开{a}并设为2700K’请撤销。", None),
)


def offered_plans(names):
    options = {
        (i, kelvin): f"现在打开{name}，并将{name}设为{kelvin} K"
        for i, name in enumerate(names) for kelvin in VALUES
    }
    options[None] = "没有一个完整操作符合原话"
    return options


def literal_present(text, kelvin):
    # Ground a chosen numeric argument. Matching a number alone cannot propose an action.
    return re.search(rf"(?<![0-9.]){kelvin}(?:\s*[Kk]|\s*开尔文)(?![A-Za-z0-9])", text) is not None


def select(scorer, observation, question, choices, reverse):
    from home_decision_provider import TiedDecision

    ordered = list(choices.items())
    if reverse:
        ordered.reverse()
    try:
        return scorer.choose(
            observation, {"question": question, "options": [v for _, v in ordered]},
            [k for k, _ in ordered], require_full_input=True,
        )
    except TiedDecision as exc:
        return None, exc.elapsed_ms


def compare(scorer, names, text, reverse):
    state = {
        "用户原话": text,
        "登记的灯": [
            {"名称": name, "电源": "关", "当前色温K": before, "支持的测试色温K": list(VALUES)}
            for name, before in zip(names, (6500, 4000), strict=True)
        ],
    }
    plan, plan_ms = select(
        scorer, state, "现在能完整执行原话要求的哪一项？两个动作、对象和最终数值均须一致。",
        offered_plans(names), reverse,
    )
    if plan is not None and not literal_present(text, plan[1]):
        plan = None
    intent, intent_ms = select(
        scorer, {"用户原话": text}, "员工当前要求我们做什么？", INTENT, reverse,
    )
    checked, verify_ms = None, 0
    if plan is not None:
        index, kelvin = plan
        check_input = {**state, "待核对的方案": [
            f"开启{names[index]}的电源", f"把{names[index]}色温调整到{kelvin} K"],
        }
        verdict, verify_ms = select(
            scorer, check_input, "如果现在照这个方案执行，与员工整句话的要求是否完全一致？",
            {"exact": "两步都要求立即执行，对象和最终参数正确，没有多做或遗漏",
             "different": "多做、漏做或做错了设备、动作、数值",
             "non_action": "现在没有要求执行，例如只查询、举例、将来、保持或还要确认"},
            reverse,
        )
        if verdict == "exact":
            checked = plan
    return {
        "joint": (plan, plan_ms),
        "intent_then_joint": (plan if intent == "compound" else None,
                              intent_ms + (plan_ms if intent == "compound" else 0)),
        "joint_then_check": (checked, plan_ms + verify_ms),
    }


def evaluate(scorer, group, cases):
    reports = {}
    for room, names in enumerate(ROOMS):
        for reverse in (False, True):
            for i, (pattern, expected) in enumerate(cases):
                for mode, (got, elapsed) in compare(scorer, names, pattern.format(a=names[0], b=names[1]), reverse).items():
                    key = (room, mode, reverse)
                    counts, times, misses = reports.setdefault(key, (Counter(), [], []))
                    counts["cases"] += 1
                    counts["correct"] += got == expected
                    counts["positive"] += expected is not None
                    counts["accepted_positive"] += expected is not None and got == expected
                    counts["false_compound"] += expected is None and got is not None
                    counts["wrong_parameters"] += expected is not None and got is not None and got != expected
                    times.append(elapsed)
                    if got != expected:
                        misses.append(i)
            for mode in ("joint", "intent_then_joint", "joint_then_check"):
                counts, times, misses = reports[(room, mode, reverse)]
                print(json.dumps(dict(group=group, room=room, reverse=reverse, mode=mode, **counts,
                                      median_ms=statistics.median(times), failed_case_indices=misses)), flush=True)


def main():
    from home_decision_provider import Scorer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--row-id-json", required=True, type=Path)
    parser.add_argument("--cases", choices=("original", "new", "both"), default="both")
    parser.add_argument("--expand-nf4", action="store_true")
    parser.add_argument("--prefill-graph", action="store_true")
    parser.add_argument("--last-token-readout", action="store_true")
    args = parser.parse_args()
    args.row_id = json.loads(args.row_id_json.read_bytes())
    args.idle_seconds = 0
    args.demo_database = Path("/tmp/home-compound-diagnostic.sqlite")
    scorer = Scorer(args)
    scorer.ensure_loaded()
    for group, cases in (("original", CASES), ("new", NEW_CASES)):
        if args.cases in (group, "both"):
            evaluate(scorer, group, cases)


if __name__ == "__main__":
    main()
