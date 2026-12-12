"""Build a reproducible synthetic set for an isolated Swift contact adapter."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from check_home_contact_request import cases, wide_cases
from home_contact_request import contact_request_questions


def prepare(root, *, factors=False):
    rng = random.Random(121301)
    aliases = [
        "东墙按钮",
        "储藏区面板",
        "转角控制盒",
        "北侧开关",
        "过道模块",
        "仪表柜控制器",
        "茶水间联控器",
        "资料室壁控",
        "展示架开关",
        "西侧接线盒",
        "入口面板",
        "窗边模块",
    ]
    frozen_cases = cases() + wide_cases()
    if factors:
        from check_home_contact_factors import extra_cases, factor_questions

        frozen_cases += [("additional", text, expected) for text, expected in extra_cases()]
    make_questions = factor_questions if factors else contact_request_questions
    held = {text for _, text, _ in frozen_cases}
    cells = defaultdict(list)
    for layout in range(24):
        count = (2, 3, 6)[layout % 3]
        names = rng.sample(aliases, count)
        devices = []
        for index, name in enumerate(names):
            relay = index % 2 == 1
            address = 2 + layout * 2 + index
            label = ("双路继电器" if relay else "开关面板") + str(address)
            # At full room size use the office topology: two single-channel and four dual-channel devices.
            single = index in (0, 2) if count == 6 else (layout + index) % 4 == 0
            outputs = 2 if relay or not single else 1
            devices.append(
                {
                    "label": label,
                    "display_name": name,
                    "product_type": 7 if relay else 13,
                    "state": {
                        "channel_power": {str(i): bool(rng.randrange(2)) for i in range(1, outputs + 1)}
                    },
                }
            )
        for device in devices:
            name = device["display_name"]
            label = device["label"]
            alt = next(d["display_name"] for d in devices if d is not device)
            for channel in device["state"]["channel_power"]:
                n = int(channel)
                numeral = "一" if n == 1 else "二"
                options = {
                    "on": [
                        (f"麻烦接通{name}的输出{n}。", (label, n, True)),
                        (f"请给{label}第{numeral}路合闸。", (label, n, True)),
                        (f"这次只接上{name}的{numeral}号接点，别的保留。", (label, n, True)),
                        (f"不要改其他路，把{name}的第{n}个触点闭合就行。", (label, n, True)),
                        (f"{name}第{numeral}路现在合上，照明不用动。", (label, n, True)),
                    ],
                    "off": [
                        (f"帮我把{name}的{n}号接点分闸。", (label, n, False)),
                        (f"现在断掉{label}第{numeral}路输出。", (label, n, False)),
                        (f"{name}留其他路原样，第{numeral}路断开。", (label, n, False)),
                        (f"灯光保持，把{name}的输出{n}切断。", (label, n, False)),
                        (f"{name}的第{n}个接点请松开。", (label, n, False)),
                    ],
                    "multiple": [
                        (f"接通{name}的第{n}路，另外把投影灯关掉。", "multiple"),
                        (f"落下遮光帘，并断开{label}第{numeral}个接点。", "multiple"),
                        (f"合上{name}和{alt}各自的第一路。", "multiple"),
                        (f"{name}一二路都断开。", "multiple"),
                        (f"先断{name}第{numeral}路，随即再把它接回。", "multiple"),
                    ],
                    "clarify": [
                        (f"合第{n}路就好。", "clarify"),
                        (f"帮忙把{name}接通其中一个输出。", "clarify")
                        if len(device["state"]["channel_power"]) > 1
                        else (f"我要切换{name}未登记的第七路。", "clarify"),
                        (f"断开{label}第八路。", "clarify"),
                        (f"{name}和{alt}里挑一个，把第{n}路合上。", "clarify"),
                        (f"让一个未出现在清单里的风机控制器第{n}路闭合。", "clarify"),
                    ],
                    "other": [
                        (f"看一眼{name}第{numeral}路是否处于闭合。", "other"),
                        (f"现在不许断开{label}的输出{n}。", "other"),
                        (f"只开顶灯，让{name}第{n}路维持原状。", "other"),
                        (f"下班时再接通{name}的第{numeral}路。", "other"),
                        (f"教我如何合上{name}第{n}个接点，先不要动。", "other"),
                    ],
                }
                for kind, examples in options.items():
                    for raw, expected in examples:
                        if raw in held:
                            raise ValueError("training and held utterances overlap")
                        rows = list(devices)
                        rng.shuffle(rows)
                        answers = (
                            (expected[:2], expected[2])
                            if isinstance(expected, tuple)
                            else (expected, "undecided")
                        )
                        if factors:
                            answers = (*expected, "single") if isinstance(expected, tuple) else (None, None, None, expected)
                        for stage, ((state, question, choices), answer) in enumerate(
                            zip(make_questions(raw, rows), answers, strict=True)
                        ):
                            keys = list(choices)
                            rng.shuffle(keys)
                            cells[stage, kind].append(
                                {
                                    "state": json.dumps(state, ensure_ascii=False),
                                    "questions": [
                                        {
                                            "kind": "choice",
                                            "question": question,
                                            "options": [choices[k] for k in keys],
                                            "gold": keys.index(answer),
                                        }
                                    ],
                                }
                            )
    result = []
    # More address rows: that question must distinguish up to ten outputs plus three non-write cases.
    budgets = [(52, 52, 34, 36, 34), (36, 36, 14, 12, 14)]
    if factors:
        budgets = [(40, 40, 16, 16, 16)] * 4
    for stage, counts in enumerate(budgets):
        for kind, count in zip(("on", "off", "multiple", "clarify", "other"), counts, strict=True):
            unique = {item["state"]: item for item in cells[stage, kind]}
            result.extend(rng.sample(list(unique.values()), count))
    rng.shuffle(result)
    data = root / "data"
    data.mkdir()
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result).encode()
    (data / "train.jsonl").write_bytes(payload)
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).touch()
    frozen = json.dumps(frozen_cases, ensure_ascii=False).encode()
    (root / "held.private.json").write_bytes(frozen)
    spec = {
        "steps": len(result) // 4,
        "rows": len(result),
        "train": hashlib.sha256(payload).hexdigest(),
        "held": hashlib.sha256(frozen).hexdigest(),
        "no_overlap": True,
    }
    (root / "design.json").write_text(json.dumps(spec), encoding="utf-8")
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factors", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, factors=args.factors)))
