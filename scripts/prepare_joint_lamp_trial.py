"""Freeze synthetic training and two held-out suites for the two-lamp decision experiment."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

from probe_lamp_field_pair import specifications


TRAIN_NAMES = ("台架灯", "绘图灯", "信箱灯", "楼梯灯", "茶案灯", "展板灯", "挂画灯", "导览灯",
               "西架灯", "东台灯", "靠背灯", "吊柜灯")
HELD_NAMES = ("陶艺角灯", "书脊灯", "衣帽间灯", "乐谱灯", "穿衣镜灯", "门牌灯")
FIELDS = ("scope", "pair", "power", "value")


def synthetic(rng, n, *, held):
    names = rng.sample(HELD_NAMES if held else TRAIN_NAMES, 4)
    labels = [f"色温灯{i}" for i in range(1, 5)]
    a, b = rng.sample(range(4), 2)
    left, right = names[a], names[b]
    goal, current = rng.sample((25, 35, 45, 55, 65, 75, 85, 95) if held else
                               (10, 20, 30, 40, 50, 60, 70, 80, 90), 2)
    bit = rng.choice((True, False))
    switch = rng.choice(("打开", "点亮") if bit else ("关闭", "熄灭"))
    devices = [dict(label=label, display_name=name, product_type=3, online=True)
               for label, name in zip(labels, names, strict=True)]
    amount = f"{goal}%"
    prior = f"{current}%"
    if n % 8 < 4:
        if held:
            forms = [f"{left}最终要{amount}的亮度，顺手{switch}{right}。", f"{right}得{switch}；{left}的亮度定在{amount}。",
                     f"虽然{left}原来是{prior}，我要它变成{amount}，还要{switch}{right}。",
                     f"一件事是{switch}{right}，另一件事是让{left}留在{amount}亮度。"]
        else:
            forms = [f"麻烦将{left}亮度设置成{amount}，还要{switch}{right}。",
                     f"先{switch}{right}，再把{left}的亮度改为{amount}。",
                     f"{left}现在{prior}，改成{amount}，{right}也请{switch}。",
                     f"{switch}{right}，同时让{left}的最终亮度是{amount}。"]
        text = forms[n % 4]
        answers = dict(scope="pair", pair=(labels[a], labels[b]), power="on" if bit else "off", value=goal)
        expected = {labels[a]: {"brightness_percent": goal}, labels[b]: {"power": bit}}
    else:
        if held:
            forms = [(f"我只需要{left}亮到{amount}；{right}留着。", "one"),
                     (f"除{switch}{right}和把{left}设到{amount}外，别忘了拉开帘子。", "other"),
                     (f"教我如何把{left}调到{amount}，同时{switch}{right}。", "passive"),
                     (f"等放假那天再{switch}{right}、把{left}调到{amount}，今天先照旧。", "passive")]
        else:
            forms = [(f"{left}亮度设到{amount}即可，{right}维持原样。", "one"),
                     (f"窗帘也需要拉上，同时把{left}设成{amount}并{switch}{right}。", "other"),
                     (f"把“{switch}{right}，将{left}亮度调成{amount}”写入示例说明。", "passive"),
                     (f"明天再将{left}变成{amount}并{switch}{right}，先不要执行。", "passive")]
        text, scope = forms[n % 4]
        answers, expected = dict(scope=scope, pair=None), None
    mentions = sorted((t for t in (prior, amount) if t in text), key=text.index)
    room = dict(devices=devices, brightness_request=dict(step_pp=10, amounts=[
        dict(literal=t, value=int(t[:-1])) for t in mentions]))
    return text, room, answers, expected


def training_rows(seed=881214):
    rng = random.Random(seed)
    seen, rows = set(), []
    n = 0
    while n < 104:
        text, room, labels, _ = synthetic(rng, n, held=False)
        if text in seen:
            continue
        seen.add(text)
        specs = specifications(text, room)
        for field, winner in labels.items():
            state, question, options = specs[field]
            order = list(options)
            rng.shuffle(order)
            rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                {"kind": "choice", "question": question, "options": [options[k] for k in order],
                 "gold": order.index(winner)}]})
        n += 1
    rng.shuffle(rows)
    return rows, seen


def prepare(frames, dest):
    rows, seen = training_rows()
    with gzip.open(frames, "rt", encoding="utf8") as f:
        original = json.load(f)
    held = []
    for row in original:
        raw = row["frame"]["user"]
        envelope = json.loads(row["frame"]["system"].split("\n", 1)[1])
        held.append(dict(suite="employee", text=raw, room=envelope["room"], expected=row["expected"]))
    if len(held) != 48 or sum(r["expected"] is not None for r in held) != 20:
        raise ValueError("Expected the frozen employee comparison")
    rng = random.Random(881215)
    for i in range(40):
        raw, room, _, expected = synthetic(rng, i, held=True)
        held.append(dict(suite="new_room", text=raw, room=room, expected=expected))
    if len({r["text"] for r in held}) != len(held) or not seen.isdisjoint(r["text"] for r in held):
        raise ValueError("Evaluation inputs overlap")
    if set(TRAIN_NAMES).intersection(d["display_name"] for r in held for d in r["room"]["devices"]
                                     if d.get("display_name")):
        raise ValueError("Training and evaluation names overlap")
    data = dest / "data"
    data.mkdir()
    wire = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    (data / "train.jsonl").write_bytes(wire)
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    frozen = json.dumps(held, ensure_ascii=False, sort_keys=True).encode()
    (dest / "held.private.json").write_bytes(frozen)
    design = dict(steps=80, train=hashlib.sha256(wire).hexdigest(), held=hashlib.sha256(frozen).hexdigest(),
                  no_overlap=True, train_examples=len(rows), train_turns=len(seen), held_turns=len(held))
    (dest / "design.json").write_text(json.dumps(design))
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.frames, args.job)))
