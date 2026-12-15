"""Freeze scope contrasts and new rooms for the packed residential decision experiment."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from freeze_lamp_pair_power import TRAIN_NAMES
from joint_lamp_decision import supervised
from joint_lamp_training import training_rows


def render_cases(names, *, held):
    a, b, c, d, extra = names
    if held:
        examples = [
            (f"这次只让{a}亮，别的照原样。", "+..."),
            (f"除了{a}照旧，另外几盏都要亮。", ".+++"),
            (f"{a}、{b}一块关了就好。", "--.."),
            (f"{a}和{b}维持原样，其余全关掉。", "..--"),
            (f"请熄掉{c}，顺便把{d}点亮。", "..-+"),
            (f"请熄掉{d}，顺便把{c}点亮。", "..+-"),
            (f"要亮的是{a}跟{c}，要灭的是{b}，{d}照旧。", "+-+."),
            (f"余下灯都亮，只给{d}留在原来的状态。", "+++."),
        ]
        controls = [
            (f"{a}、{b}一块关了，空调风速也降一档。", 3),
            (f"把{d}关了并把{a}调到一半亮。", 3),
            (f"等会议结束才需要把{c}点亮。", 1),
            (f"帮我解释『请熄掉{c}，顺便把{d}点亮』是让谁做什么。", 2),
        ]
        same = f"只需要让{b}和{extra}一起熄掉。"
    else:
        examples = [
            (f"亮{a}这一盏就够了，其他维持。", "+..."),
            (f"留着{a}不改，把余下灯都点上。", ".+++"),
            (f"只处理{b}和{c}，让它们灭。", ".--."),
            (f"除去{b}跟{c}，余下两盏都灭。", "-..-"),
            (f"把{a}点上；{d}我想叫它熄灭。", "+..-"),
            (f"把{d}点上；{a}我想叫它熄灭。", "-..+"),
            (f"亮起{a}与{b}，熄掉{d}，留下{c}不变。", "++.-"),
            (f"这几盏里面，{c}保持，余下的点亮。", "++.+"),
        ]
        controls = [
            (f"仅{b}要开，此外加大暖气。", 3),
            (f"让{c}熄掉，接着把{d}的亮度升到八成。", 3),
            (f"下回我进屋后，才点亮{b}。", 1),
            (f"给我举例说明怎么让{a}灭掉。", 2),
        ]
        same = f"只把{b}还有{extra}这两盏都关掉。"

    for text, goals in examples:
        yield text, list(names[:4]), 0, goals
    for text, scope in controls:
        yield text, list(names[:4]), scope, None
    # The exact same sentence is executable in just one of two registered inventories.
    yield same, [a, b, c, extra], 0, ".-.-"
    yield same, [a, b, c, d], 3, None


def shuffled(case, rng):
    text, names, scope, goals = case
    order = rng.sample(range(len(names)), len(names))
    return text, [names[i] for i in order], scope, None if goals is None else "".join(goals[i] for i in order)


def build(archive):
    rng = random.Random(133)
    train = rng.sample(training_rows(), 88)
    for _ in range(12):
        for example in render_cases(rng.sample(TRAIN_NAMES, 5), held=False):
            train.append(supervised(*shuffled(example, rng)))
    rng.shuffle(train)
    cases = list(archive)
    rooms = [
        ["松针灯", "琥珀灯", "丝绒灯", "春汀灯", "铜环灯"],
        ["格子灯", "织锦灯", "水纹灯", "莲台灯", "岩壁灯"],
        ["隔扇灯", "西廊灯", "茶盏灯", "藤篮灯", "砂岩灯"],
    ]
    for room in rooms:
        for example in render_cases(room, held=True):
            text, names, scope, goals = shuffled(example, rng)
            cases.append(dict(text=text, names=names, want=goals, suite="contrast",
                              kind="scope" if scope else ("opposite" if "+" in goals and "-" in goals else "uniform")))
    states = [json.loads(row["state"]) for row in train]
    if (set(x["员工原话"] for x in states) & {c["text"] for c in cases}
            or set(TRAIN_NAMES) & {n for c in cases for n in c["names"]}):
        raise ValueError("Overlapping training and held corpus")
    return train, cases


def freeze(source, output):
    train, cases = build(json.loads(source.read_bytes()))
    output.mkdir(exist_ok=True, parents=True)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train).encode()
    held = json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()
    design = dict(held=hashlib.sha256(held).hexdigest(), train=hashlib.sha256(data).hexdigest(),
                  steps=64, no_overlap=True, samples=len(cases))
    for name, payload in [("train.jsonl", data), ("held.private.json", held),
                          ("design.json", json.dumps(design).encode())]:
        with (output / name).open("xb") as f:
            f.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    freeze(args.archive, args.output)
