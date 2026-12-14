"""Build synthetic booking examples using recognizers-text-date-time 1.0.2a2 and emoji 1.7.0.

Pass the frozen evaluation bundle so that its utterances are excluded. All
inputs and outputs for a run belong in a private experiment directory.
"""

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from home_scene_booking import REVIEW, VERDICTS, calendar_choices

NAMES = (
    "闭店巡查",
    "静夜",
    "来访接待",
    "午后休憩",
    "早班准备",
    "电影时光",
    "亲子活动",
    "展览散场",
    "早餐备餐",
    "排练",
    "休息暂停",
    "音乐欣赏",
)
DIGITS = "零一二三四五六七八九"


def calendar_matches(text, reference):
    from recognizers_date_time import recognize_datetime

    entities = recognize_datetime(
        text, "zh-cn", reference=reference.replace(tzinfo=None), fallback_to_default_culture=False
    )
    return [
        {
            "text": item.text,
            "times": sorted(
                {
                    v["value"]
                    for v in item.resolution["values"]
                    if v.get("type") == "datetime" and isinstance(v.get("value"), str)
                }
            ),
        }
        for item in entities
        if item.type_name == "datetimeV2.datetime"
    ]


def chinese_number(n):
    if n < 10:
        return DIGITS[n]
    return (DIGITS[n // 10] if n >= 20 else "") + "十" + (DIGITS[n % 10] if n % 10 else "")


def build_examples(excluded, *, seed=102, count=320):
    rng = random.Random(seed)
    zone = timezone(timedelta(hours=8))
    rows = []
    seen = set(excluded)
    while len(rows) < count:
        i = len(rows)
        reference = datetime(2027, 2, 1, 13, tzinfo=zone) + timedelta(days=rng.randrange(180))
        names = rng.sample(NAMES, rng.choice((2, 3, 4)))
        scenes = [
            {"id": f"s{index}", "name": name, "description": f"已保存的{name}设置"}
            for index, name in enumerate(names)
        ]
        chosen = rng.randrange(len(names))
        name = names[chosen]
        day = rng.choice((1, 2, 3, 9, 20))
        hour = rng.randrange(24)
        minute = rng.choice((0, 0, 0, 5, 10, 15, 22, 27, 30, 35, 45, 50, 59))
        at = (reference + timedelta(days=day)).replace(hour=hour, minute=minute)
        date = {1: "明天", 2: "后天"}.get(day, f"{at.month}月{at.day}日")
        period = "凌晨" if hour < 6 else "上午" if hour < 12 else "下午" if hour < 18 else "晚上"
        hr = chinese_number(hour % 12 or 12)
        mins = "" if minute == 0 else "半" if minute == 30 else chinese_number(minute) + "分"
        if rng.random() < 0.45:
            clock = f"{hour:02}:{minute:02}"
        else:
            clock = f"{period}{hr}点{mins}"
        stamp = date + clock
        variant = i % 12
        mode = "create"
        if variant in (5, 6):
            mode = "clarify"
            stamp = date + chinese_number(rng.randint(1, 11)) + "点" if variant == 5 else date
        if variant == 7:
            mode = "clarify"
            name = "未指定的另一套场景"
        stem = rng.choice(("运行{}", "打开{}场景", "启动{}", "执行{}", "切换到{}")).format(name)
        text = rng.choice(
            (
                "{stamp}帮我{stem}",
                "请安排{stamp}{stem}",
                "{stem}，时间排在{stamp}。",
                "我想在{stamp}{stem}。",
                "约个{stamp}的{name}吧。",
            )
        ).format(stem=stem, stamp=stamp, name=name)
        if variant >= 8:
            mode = "delegate"
            text = rng.choice(
                (
                    "撤销之前的预约：{}",
                    "别建立这条预约：{}",
                    "讲一下如何设置：{}，现在只要说明。",
                    "把这句话写进说明书：{}",
                    "把原先的预约改成：{}",
                    "有人提到“{}”，帮我翻译。",
                    "如果我说“{}”会发生什么？",
                    "提醒我问同事能否这样安排：{}，暂不运行。",
                )
            ).format(text)
        if variant == 11:
            text = f"每天{clock}{stem}。"
        if text in seen:
            continue
        (state, question, choices), proposals = calendar_choices(
            text, scenes, calendar_matches(text, reference), reference
        )
        expected = (scenes[chosen]["id"], at.astimezone(timezone.utc).isoformat())
        label = (
            expected
            if mode == "create" and expected in proposals
            else "delegate"
            if mode == "delegate"
            else "clarify"
        )
        if i % 5 == 0 and proposals:
            key = label if label in proposals and rng.random() < 0.65 else rng.choice(list(proposals))
            state = {**state, "待核对的完整预约": choices[key]}
            question, choices, label = REVIEW, VERDICTS, key == label
        ordered = list(choices)
        rng.shuffle(ordered)
        rows.append(
            {
                "state": json.dumps(state, ensure_ascii=False),
                "questions": [
                    {
                        "kind": "choice",
                        "question": question,
                        "options": [choices[k] for k in ordered],
                        "gold": ordered.index(label),
                    }
                ],
            }
        )
        seen.add(text)
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("held", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    held = json.loads(args.held.read_bytes())["cases"]
    examples = build_examples({row["text"] for row in held})
    with args.output.open("x", encoding="utf8", newline="\n") as file:
        for row in examples:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
