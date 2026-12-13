"""Prepare matched examples for contact direction and whole-group scope."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from diagnose_contact_axes import contact_axis_questions
from home_full_contact_training import DEVICES

ROOMS = ("排练间", "图书室", "东配楼", "合班教室", "值班室", "放映间", "工艺工坊", "三层西侧", "数控教室", "学术厅")
CLOSE = ("接通", "闭合", "合上", "接成通路", "打到导通位")
OPEN = ("断开", "分断", "拉开", "切成开路", "打到断开位")
PAIRS = (
    "请将{family}的所有接点逐个{verb}。",
    "这次每路都要{verb}，范围是{family}全体设备。",
    "全部{family}上每一个通道，都给我{verb}。",
    "麻烦现在把{family}的触点全部{verb}。",
    "{family}每台设备上的输出都{verb}，一个不漏。",
)
PASSIVE = (
    "我需要一句介绍“{verb}所有{family}触点”的文字，写出来给我。",
    "等接到通知再{verb}所有{family}的各路，眼下别动。",
    "告诉我怎么才能把全部{family}上的接点{verb}。",
    "所有{family}触点是否已经在目标状态？给我读数。",
    "更正记录里的“{verb}全部{family}接点”几个字。",
)


def examples(i, kind):
    family = DEVICES[kind][i % len(DEVICES[kind])]
    family_scope = "panel" if kind == 13 else "relay"
    close, opened = CLOSE[i % len(CLOSE)], OPEN[i % len(OPEN)]
    for direction, verb, opposite in (("close", close, opened), ("open", opened, close)):
        yield PAIRS[i % len(PAIRS)].format(family=family, verb=verb), family_scope, direction
        yield f"之前说的{opposite}取消，改为现在把{family}每一台的每一路都{verb}。", family_scope, direction

    partial = "close" if i % 2 else "open"
    partial_verb = close if partial == "close" else opened
    yield f"所有{family}只把第一个通道{partial_verb}，其他通道保持。", "subset", partial
    yield f"{family}的第一个接点要{close}，余下的接点一律{opened}。", "subset", "different"
    yield PASSIVE[i % len(PASSIVE)].format(family=family, verb=partial_verb), "other", "none"
    # Vary the fourth control across different devices, conditional/user-facing and ambiguous scope.
    if i % 3 == 0:
        yield f"将{family}本体的指示灯全熄掉，各路接点保持原样。", "other", "none"
    elif i % 3 == 1:
        yield f"{family}的所有接点都{partial_verb}，还要把百叶帘调到一半。", "other", partial
    else:
        yield f"先{partial_verb}未指名设备的所有接点，具体哪类装置还没说。", "other", partial


def prepare(root):
    held_file = root / "held.private.json"
    held = {item[1] for item in json.loads(held_file.read_bytes())}
    rng = random.Random(121331)
    rows, seen = [], set()
    counts = Counter()
    for i, place in enumerate(ROOMS):
        devices = [
            {"label": names[0]+str(n+1), "display_name": place+names[0]+str(n+1),
             "product_type": kind, "online": True,
             "state": {"channel_power": {str(j): bool((n+j+i) % 2) for j in (1, 2)}}}
            for kind, names in DEVICES.items() for n in range(1+(i % 3))
        ]
        rng.shuffle(devices)
        for k in (7, 13):
            for utterance, scope, direction in examples(i, k):
                # Each scope/direction pair shares the same raw text and observations.
                raw = place + ("这边，" if (i + int(k == 7)) % 2 else "，") + utterance
                if raw in seen or raw in held:
                    raise ValueError("Repeated utterance or evaluation overlap")
                seen.add(raw)
                questions = contact_axis_questions(raw, {"devices": devices})
                for (state, question, options), key in zip(questions, (scope, direction), strict=True):
                    order = list(options)
                    rng.shuffle(order)
                    rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                        {"kind": "choice", "question": question,
                         "options": [options[k] for k in order], "gold": order.index(key)}]})
                    counts[key] += 1
    rng.shuffle(rows)
    if len(seen) != 160 or len(rows) != 320:
        raise ValueError("Incomplete paired training set")
    folder = root / "data"
    folder.mkdir()
    data = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows).encode()
    (folder/"train.jsonl").write_bytes(data)
    for split in ("validation", "test"):
        (folder/(split+".jsonl")).write_bytes(b"")
    receipt = {"steps": 80, "examples": len(rows), "utterances": len(seen), "classes": dict(counts),
               "no_overlap": True, "train": hashlib.sha256(data).hexdigest(),
               "held": hashlib.sha256(held_file.read_bytes()).hexdigest()}
    (root/"design.json").write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
