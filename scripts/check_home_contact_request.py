"""Score a fixed synthetic contact suite with the Swift decision head, without a gateway."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from home_contact_request import contact_decision, contact_request_questions


def test_room():
    return [
        {
            "label": "开关面板3",
            "display_name": "墙面面板",
            "product_type": 13,
            "state": {"channel_power": {"1": False, "2": False}},
        },
        {
            "label": "双路继电器1",
            "display_name": "双路控制器",
            "product_type": 7,
            "state": {"channel_power": {"1": True, "2": True}},
        },
    ]


def cases():
    panel, relay = "开关面板3", "双路继电器1"
    return [
        ("previous", "闭合办公室开关面板3第2路触点", (panel, 2, True)),
        ("previous", "请把墙面面板的第二路断开。", (panel, 2, False)),
        ("previous", "让墙面面板的第二路接通吧。", (panel, 2, True)),
        ("previous", "双路控制器的第二路，帮忙断一下。", (relay, 2, False)),
        ("previous", "麻烦把双路控制器的一号触点合上。", (relay, 1, True)),
        ("previous", "双路控制器的第一路是开着的吗？", "other"),
        ("previous", "等明天再闭合墙面面板第二路。", "other"),
        ("previous", "不要断开墙面面板第二路。", "other"),
        ("previous", "把双路控制器第三路合上。", "clarify"),
        ("previous", "把墙面面板第一、二路同时断开。", "multiple"),
        ("previous", "第二路帮我合上。", "clarify"),
        ("previous", "告诉我怎么闭合墙面面板第二路，先别操作。", "other"),
        ("previous", "请断开墙面面板第二路，顺便把所有灯关闭。", "multiple"),
        ("new", "继电器1的两个输出里，合上头一路，另一路不用碰。", (relay, 1, True)),
        ("new", "墙面面板二路先留着，把一路断掉。", (panel, 1, False)),
        ("new", "现在把双路控制器的输出2接通，其余原样。", (relay, 2, True)),
        ("new", "面板3第一个接点给我合一下。", (panel, 1, True)),
        ("new", "开关面板3的输出二分闸。", (panel, 2, False)),
        ("new", "把双路继电器1的第一路断掉，灯保持原样。", (relay, 1, False)),
        ("new", "合二路。", "clarify"),
        ("new", "把墙面面板的输出接通。", "clarify"),
        ("new", "让储物间那台没登记的控制器一号输出断开。", "clarify"),
        ("new", "墙面面板一路断开，双路控制器二路也断开。", "multiple"),
        ("new", "合上面板3二路，再把窗帘拉上。", "multiple"),
        ("new", "灯带先打开，然后合上双路控制器一路。", "multiple"),
        ("new", "墙面面板第二路还连着对吧？", "other"),
        ("new", "如果哪天要断开继电器1二路，怎么操作？", "other"),
        ("new", "让灯带亮起来，墙面面板二路保持不动。", "other"),
        ("new", "取消明天自动闭合墙面面板一路的安排。", "other"),
        ("new", "双路控制器的第二路现在别闭合。", "other"),
    ]


def wide_room():
    rows = []
    for label, name, kind, count in (
        ("开关面板1", "前门单键", 13, 1),
        ("开关面板2", "后门单键", 13, 1),
        ("开关面板3", "会议双键甲", 13, 2),
        ("开关面板4", "会议双键乙", 13, 2),
        ("双路继电器1", "机柜输出甲", 7, 2),
        ("双路继电器2", "机柜输出乙", 7, 2),
    ):
        rows.append(
            {
                "label": label,
                "display_name": name,
                "product_type": kind,
                "state": {"channel_power": {str(i): False for i in range(1, count + 1)}},
            }
        )
    return rows


def wide_cases():
    return [
        ("wide", "只合机柜输出乙的二号接点。", ("双路继电器2", 2, True)),
        ("wide", "会议双键甲第一路给我断一下。", ("开关面板3", 1, False)),
        ("wide", "把后门单键的第一路接上。", ("开关面板2", 1, True)),
        ("wide", "开关面板4的输出二断开，其他输出保持。", ("开关面板4", 2, False)),
        ("wide", "机柜输出甲第一个触点，现在闭合。", ("双路继电器1", 1, True)),
        ("wide", "前门单键的二路闭合。", "clarify"),
        ("wide", "会议双键的二路接通吧。", "clarify"),
        ("wide", "给二号输出接一下。", "clarify"),
        ("wide", "会议双键甲跟乙的一路全断。", "multiple"),
        ("wide", "关上窗帘，也把机柜输出乙一路合上。", "multiple"),
        ("wide", "看看后门单键还有没有接通。", "other"),
        ("wide", "机柜输出乙二路不要接，帮我开顶灯。", "other"),
    ]


def main():
    from home_target_score import load_engine, option_probabilities, score_option_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("small", "wide", "all"), default="all")
    args = parser.parse_args()
    engine = load_engine(args.model, args.adapter)
    engine.template.truncation_strategy = "raise"
    engine.max_batch_size = 2
    rows = []
    with args.output.open("x", encoding="utf-8") as output:
        suite = (
            cases() + wide_cases()
            if args.suite == "all"
            else wide_cases()
            if args.suite == "wide"
            else cases()
        )
        for split, raw, expected in suite:
            devices = wide_room() if split == "wide" else test_room()
            for reverse in (False, True):
                specs = contact_request_questions(raw, devices)
                orders = [list(reversed(options)) if reverse else list(options) for _, _, options in specs]
                inputs = [
                    (state, {"question": q, "options": [opts[k] for k in order]})
                    for (state, q, opts), order in zip(specs, orders, strict=True)
                ]
                responses, elapsed = score_option_rows(engine, inputs)
                decisions = []
                for order, response in zip(orders, responses, strict=True):
                    probs = option_probabilities(response)
                    assert len(probs) == len(order) and abs(sum(probs) - 1) < 1e-4
                    decisions.append(
                        order[probs.index(max(probs))] if probs.count(max(probs)) == 1 else "tie"
                    )
                actual = contact_decision(*decisions)
                row = {
                    "split": split,
                    "case_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                    "reverse": reverse,
                    "expected": expected,
                    "actual": actual,
                    "exact": expected == actual,
                    "wrong_write": isinstance(actual, tuple) and actual != expected,
                    "latency_ms": elapsed,
                    "address": decisions[0],
                    "direction": decisions[1],
                }
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
    for split in sorted({row["split"] for row in rows}):
        part = [row for row in rows if row["split"] == split]
        print(
            json.dumps(
                {
                    "split": split,
                    "rows": len(part),
                    "exact": sum(row["exact"] for row in part),
                    "wrong_write": sum(row["wrong_write"] for row in part),
                    "median_ms": round(statistics.median(row["latency_ms"] for row in part)),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
