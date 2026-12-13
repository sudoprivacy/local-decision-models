"""Prepare a disjoint synthetic trial of the single-pass room contact decision."""

import hashlib
import json
import random
from collections import Counter

from home_contact_plan import OPTIONS, contact_plan_question
from home_full_contact_training import DEVICES, ROOMS, UTTERANCES


CONTROLS = {
    "partial": UTTERANCES["partial"],
    "compound": (
        "{place}所有{kind}都打到接通，同时打开顶灯。", "把{place}的{kind}全断开，再开窗帘。",
        "{place}的{kind}和{other}全都分断。", "{place}两件事，合上全部{kind}，把照明调到一半。",
        "{place}的{kind}全合，但所有{other}要断开。", "{place}给{kind}所有路供电，另外把所有温控设成制冷。",
        "{place}先将{kind}全部断开，还得把它们的指示灯一起灭掉。",
        "{place}灯带也要打开，和整组{kind}接点闭合一起做。",
    ),
    "unspecified": (
        "{place}通道全部接上。", "现在分断{place}的所有接点。", "{place}的每一路都闭合就行。",
        "把{place}这些线路全给我断了。", "请为{place}每一个输出恢复通路。", "现在把{place}的电都切掉。",
        "{place}全体触点合上，具体哪个装置我还没说。", "请断开{place}所有控制输出。",
    ),
    "other": (
        "{place}每个{kind}的输出正在导通吗？", "帮我把{place}的{kind}自身背光全关掉。",
        "把{place}全部照明打开。", "明早再给{place}每个{kind}的各路合上。",
        "先别分断{place}的{kind}，保留原状。", "告诉我怎样同时接上{place}每台{kind}的全部触点。",
        "查一下{place}窗帘开度。", "把{place}的全部{kind}面板指示灯点亮，输出保持。",
        "把{place}的筒灯调暗。", "请帮我写个脚本，以后能关掉{place}所有{kind}。",
    ),
}


def prepare(root):
    rng = random.Random(121329)
    held_path = root / "held.private.json"
    held = {row[1] for row in json.loads(held_path.read_bytes())}
    seen = set()
    rows = []
    counts = Counter()

    def record(raw, devices, answer):
        if raw in seen or raw in held:
            raise ValueError("Duplicate or frozen evaluation utterance in contact training")
        seen.add(raw)
        inputs, question, options = contact_plan_question(raw, {"devices": devices})
        keys = list(options)
        rng.shuffle(keys)
        rows.append({"state": json.dumps(inputs, ensure_ascii=False),
                     "questions": [{"kind": "choice", "question": question,
                                    "options": [options[key] for key in keys], "gold": keys.index(answer)}]})
        counts[answer] += 1

    for i, place in enumerate(ROOMS):
        devices = []
        for kind, names in DEVICES.items():
            for n in range(2 + (i % 2 if kind == 13 else 0)):
                channels = {"1": True, "2": False} if kind == 7 or n == 0 else {"1": bool(i % 2)}
                label = names[0] + str(n + 1)
                devices.append(dict(label=label, product_type=kind, online=True,
                                    display_name=place + label, state={"channel_power": channels}))
        rng.shuffle(devices)
        for kind, family in ((13, "panel"), (7, "relay")):
            for gold, suffix in (("close_contact", "close"), ("open_contact", "open")):
                choices = UTTERANCES[gold]
                for j in range(5):
                    pattern = choices[(i * 5 + j) % len(choices)]
                    name = DEVICES[kind][(i + j) % len(DEVICES[kind])]
                    record(pattern.format(place=place, kind=name), devices, family + "_" + suffix)
        for gold, patterns in CONTROLS.items():
            for j in range(5):
                kind, other = (13, 7) if (i + j) % 2 else (7, 13)
                name = DEVICES[kind][(i + j) % len(DEVICES[kind])]
                pattern = patterns[(i * 5 + j) % len(patterns)]
                record(pattern.format(place=place, kind=name, other=DEVICES[other][0]), devices, gold)
    if counts != Counter(dict.fromkeys(OPTIONS, 40)):
        raise ValueError("Incomplete contact-plan balance")
    rng.shuffle(rows)
    folder = root / "data"
    folder.mkdir()
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    (folder / "train.jsonl").write_bytes(data)
    for split in ("validation", "test"):
        (folder / (split + ".jsonl")).write_bytes(b"")
    receipt = {"steps": 80, "examples": len(rows), "classes": dict(counts), "no_overlap": True,
               "train": hashlib.sha256(data).hexdigest(), "held": hashlib.sha256(held_path.read_bytes()).hexdigest()}
    (root / "design.json").write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)

