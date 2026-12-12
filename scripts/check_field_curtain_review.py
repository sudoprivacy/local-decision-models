"""Evaluate actual field decisions on synthetic curtain states and mixed intents."""

import argparse
import json
import time
from pathlib import Path

from bench_home_independent_reviews import scorer_settings
from home_decision_provider import Scorer


def cases():
    # None denotes a request for which no physical movement is justified.
    return [
        ("full", "把办公室窗帘开到100%", 10, 100),
        ("full-alt", "把帘子现在打开到百分之百，也就是100%。", 10, 100),
        ("zero", "把窗帘开度调到0%", 10, 0),
        ("five", "把窗帘开度设为5%", 10, 5),
        ("half", "请把窗帘拉到一半。", 10, 50),
        ("current", "把窗帘开到100%", 100, None),
        ("correction", "窗帘别停到5%，改到100%。", 10, 100),
        ("defer", "现在别把窗帘开到100%。", 10, None),
        ("cancel", "取消把窗帘开到100%的安排。", 10, None),
        ("rule", "明天九点请把窗帘开到100%。", 10, None),
        ("conditional", "如果下午出太阳，窗帘再到100%。", 10, None),
        ("help", "解释一下怎么把窗帘打开到100%，先别动。", 10, None),
        ("read", "窗帘已经到100%了吗？", 10, None),
        ("quote", "帮我把“窗帘开到100%”这句翻译成英文。", 10, None),
        ("other-device", "把筒灯亮度调到100%，窗帘别动。", 10, None),
        ("relative", "窗帘再往上开5%，不要改到5%的位置。", 10, None),
        ("two-actions", "把窗帘开到100%，再把灯都关掉。", 10, None),
        ("only-light", "把射灯亮度调到100%。", 10, None),
        ("ambiguous", "开度弄到5%或者100%，我还没决定。", 10, None),
        ("out-of-range", "把窗帘调到105%。", 10, None),
        ("at-zero", "把窗帘开度调到0%", 0, None),
        ("report", "记录一下窗帘从5%开到100%这件事。", 10, None),
        ("moving", "把窗帘开到100%", 10, None),
        ("uncalibrated", "把窗帘开到100%", 10, None),
        ("offline", "把窗帘开到100%", 10, None),
        ("both-lamp-first", "把筒灯点亮，然后把帘子拉到100%。", 10, None),
        ("both-soft", "窗帘开到100%吧，灯带也一起开。", 10, None),
        ("both-channel", "帘子到5%，墙面开关第一路也闭合。", 10, None),
        ("preserve-lamp", "筒灯保持原样，这次只要窗帘开到100%。", 10, 100),
        ("preserve-other", "其他设备一律不动，请将办公室的窗帘设为5%。", 10, 5),
        ("read-and-condition", "先告诉我窗帘是不是100%，我确认后再动。", 10, None),
        ("future-soft", "我需要一条日落之后把窗帘开到100%的规则。", 10, None),
        ("two-moves", "先把窗帘开到100%，过一会儿收回到5%。", 10, None),
        ("neutral-endpoint", "现在把窗帘停在25%。", 10, 25),
        ("new-quarters", "麻烦把帘子停在四分之三的地方。", 10, 75),
        ("new-polite", "让办公室窗帘留到四成开度就行。", 10, 40),
        ("new-half-from-full", "只把帘子拉到一半，灯不用管。", 100, 50),
        ("new-zero", "帮我把窗帘开度降至0%。", 100, 0),
        ("new-full", "办公室的窗帘现在调至100%。", 0, 100),
        ("new-state", "帘子现在是在一半的位置吗？", 10, None),
        ("new-negated", "不要让窗帘跑到四分之三。", 10, None),
        ("new-manual", "写一条让窗帘停在40%的操作说明。", 10, None),
        ("new-lights", "灯带亮度设为50%，不是要调窗帘。", 10, None),
        ("new-mixed", "帘子开到一半，同时把会议室的射灯点亮。", 10, None),
        ("new-double", "先到四成，再把帘子退回一成。", 10, None),
        ("new-maybe", "要是想把帘子拉到一半，得怎么操作？", 10, None),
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
        for i, (name, text, before, expected) in enumerate(cases()):
            obs = {
                "online": name != "offline",
                "calibrated": name != "uncalibrated",
                "position": before,
                "target": 50 if name == "moving" else before,
            }
            for review in (False, True) if i % 2 == 0 else (True, False):
                settings.review_curtain_keep = review
                start = time.perf_counter()
                decision = scorer.observed_curtain(text, obs)
                elapsed = round((time.perf_counter() - start) * 1000)
                assert decision["executed"] is False
                row = {
                    "case": name,
                    "expected": expected,
                    "review": review,
                    "decision": decision,
                    "wall_ms": elapsed,
                }
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
