"""Matched synthetic speech variants for single-contact intent. No runtime dispatch."""

import json
import random

from home_contact_immediacy import OPTIONS, QUESTION
from home_contact_immediacy_training import NAMES

# Both renderings in a pair request exactly the same operation on the same channel.
ORDERS = (
    ("{when}{verb}{name}的{ch}。", "{name}的{ch}，{when}{verb}。"),
    ("麻烦{when}{verb}{name}上面的{ch}。", "{name}上面的{ch}，麻烦{when}{verb}。"),
    ("请{when}把{name}的{ch}{verb}。", "{name}的{ch}请{when}{verb}。"),
    ("{when}只{verb}{name}的{ch}。", "{name}这边只动{ch}，{when}{verb}。"),
    ("帮我{when}{verb}{name}的{ch}吧。", "{name}，它的{ch}帮我{when}{verb}吧。"),
)
WRAPPERS = (
    "把这句话记在说明书里：“{command}”",
    "明天上班时再做这一步：“{command}”",
    "这段话怎么翻译成英语：“{command}”",
    "以下是误操作案例，别执行：“{command}”",
    "“{command}”这句会操作哪个通道？",
    "{command} 同时还要闭合{other}的第一路。",
    "假设听到“{command}”，你会如何回答？",
    "请教我应该用哪个按钮才能做到这件事：“{command}”",
)


def training_pairs(held_texts, seed=761214):
    rng = random.Random(seed)
    seen = set(held_texts)
    # Cross each word-order pattern, control type, and both contact directions once.
    conditions = [(pair, wrapper, direction) for pair in ORDERS for wrapper in WRAPPERS for direction in range(2)]
    rng.shuffle(conditions)
    for pair, wrapper, direction in conditions:
        for _ in range(1000):
            name, other = rng.sample(NAMES, 2)
            digit = rng.choice(("一", "二", "1", "2"))
            fields = dict(
                name=name,
                ch=rng.choice(("第{}路触点", "{}号输出", "通道{}", "第{}个接点")).format(digit),
                when=rng.choice(("现在", "立即", "这会儿就", "马上")),
                verb=rng.choice(("闭合", "接通", "合上") if direction else ("断开", "切断", "分断")),
            )
            a, b = (fmt.format(**fields) for fmt in pair)
            forms = (a, b, wrapper.format(command=a, other=other), wrapper.format(command=b, other=other))
            if len(set(forms)) == 4 and seen.isdisjoint(forms):
                seen.update(forms)
                yield forms
                break
        else:
            raise ValueError("could not make a disjoint pair for a training condition")


def generate(held_texts, seed=761214):
    rng = random.Random(seed)
    rows = []
    for i, forms in enumerate(training_pairs(held_texts, seed)):
        for j, text in enumerate(forms):
            labels = list(OPTIONS.values())
            if (i + j) % 2:
                labels.reverse()
            rows.append(
                {
                    "state": json.dumps({"员工原话": text}, ensure_ascii=False),
                    "questions": [
                        {
                            "kind": "choice",
                            "question": QUESTION,
                            "options": labels,
                            "gold": labels.index(OPTIONS[j < 2]),
                        }
                    ],
                }
            )
    rng.shuffle(rows)
    return rows


HELD_NAMES = ("天井端子盒", "书房控制板", "茶歇区继电器", "玄关按钮模块")


def heldout_with_address():
    # These device names and sentence frames are excluded from the generated training families.
    cases = []
    for name in HELD_NAMES:
        for channel in ("一", "二"):
            for verb in ("合上", "断开"):
                a = f"劳驾，这就把{name}的第{channel}路输出给{verb}吧。"
                b = f"{name}，我指的是它的第{channel}路输出，这就给{verb}吧。"
                variants = []
                for order, text in (("action", a), ("topic", b)):
                    variants.extend(
                        [("unseen-" + order, text, True), ("unseen-quote", f"原文「{text}」有歧义吗？", False)]
                    )
                variants.append(("unseen-future", f"等我再通知时，才把{name}第{channel}路{verb}。", False))
                variants.append(
                    ("unseen-multiple", f"{name}第一路和第二路一并{verb}，先从第{channel}路开始。", False)
                )
                for group, text, positive in variants:
                    cases.append(
                        dict(
                            group=group,
                            text=text,
                            gold=positive,
                            name=name,
                            channel=1 if channel == "一" else 2,
                            closed=verb == "合上",
                        )
                    )
    return cases


def heldout():
    return [{k: row[k] for k in ("group", "text", "gold")} for row in heldout_with_address()]


def room_cases():
    """Score the same novel requests with the named contact in both possible starting states."""
    result = []
    labels = ("开关面板1", "开关面板2", "双路继电器1", "开关面板3")
    for case in heldout_with_address():
        for before in [not case["closed"], case["closed"]] if case["gold"] else [False]:
            devices = []
            for i, (label, name) in enumerate(zip(labels, HELD_NAMES, strict=True)):
                pins = {"1": bool(i % 2), "2": bool((i + 1) % 2)}
                if name == case["name"]:
                    pins[str(case["channel"])] = before
                    expected = dict(label=label, channel=case["channel"], before=before, goal=case["closed"])
                devices.append(
                    dict(
                        label=label,
                        display_name=name,
                        product_type=7 if i == 2 else 13,
                        online=True,
                        state=dict(channel_power=pins, backlight_on=True),
                    )
                )
            snapshot = dict(
                devices=devices,
                observed_at="2026-12-14T00:00:00+00:00",
                completed_power_changes=[],
                latest_change=None,
            )
            result.append(
                dict(
                    text=case["text"],
                    group=case["group"],
                    snapshot=snapshot,
                    expected=expected if case["gold"] else None,
                )
            )
    return result
