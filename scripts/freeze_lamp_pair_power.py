"""Freeze synthetic training turns and evaluate on separate names and phrasing."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from lamp_pair_power import CHOICES, question

TRAIN_NAMES = "工位灯 花盆灯 炉边灯 钢琴灯 展台灯 木架灯 过道灯 餐边灯".split()
HELD_NAMES = "溪亭灯 档案灯 晒台灯 玄台灯 天井灯 拐角灯 试衣灯 吧台灯".split()


def prompts(names, holdout):
    a, b, c, d = names
    on, off = ("开启", "熄灭") if holdout else ("打开", "关掉")
    patterns = [
        ("opposite", f"把{a}{on}，把{b}{off}。", f"{a}我要亮的，{b}我要灭的。", "+-.."),
        ("opposite", f"{on}{b}，{off}{a}。", f"{a}熄了就好，{b}则给我点着。", "-+.."),
        ("opposite", f"{c}不要动，{off}{a}，{on}{d}。", f"{d}点起来，其余照旧，只有{a}还要熄下去。", "-..+"),
        ("opposite", f"{a}和{d}都{on}，另两盏{off}。", f"请让{b}与{c}暗下来，把剩下两处点亮。", "+--+"),
        ("opposite", f"{c}和{d}都{off}，再{on}{a}。", f"{a}开启，{b}保持，另外的两处都熄掉。", "+.--"),
        (
            "opposite",
            f"先{on}{a}，{d}也{on}，{b}则{off}，{c}保持。",
            f"要亮的是{d}、{a}，要灭的是{b}，{c}维持。",
            "+-.+",
        ),
        ("uniform", f"{a}除外，全都{off}。", f"留下{a}不碰，余下的全都熄掉。", ".---"),
        ("uniform", f"所有灯一起{on}。", "现在让这个房间每盏灯都亮起来。", "++++"),
        ("uniform", f"只{off}{c}。", f"我只想让{c}熄掉。", "..-."),
        ("defer", f"下周再{on}{a}和{off}{b}。", f"下次来我才会让{a}亮、{b}灭。", None),
        ("quote", f"帮我写一句“{on}{b}，{off}{a}”。", f"如果我要{a}熄、{b}亮，该怎么说？", None),
        ("mixed-other", f"{on}{d}，然后拉上窗帘。", f"一并帮我做两件事，{b}点亮、帘子合上。", None),
        ("unknown", f"{on}陌生花灯，{off}{a}。", f"外院那颗未登记的灯也和{a}一起点起来。", None),
        ("hold", f"先别{on}{a}，也别{off}{b}。", "算了，全屋都维持，刚说的开关先别做。", None),
    ]
    return [(kind, later if holdout else train, want) for kind, train, later, want in patterns]


def make(root, archive):
    rng = random.Random(1251215)
    rows = defaultdict(list)
    texts = set()
    for _ in range(50):
        order = rng.sample(range(4), 4)
        names = rng.sample(TRAIN_NAMES, 4)
        registered = [names[i] for i in order]
        for _, text, want in prompts(names, False):
            if text in texts:
                continue
            texts.add(text)
            for pair in [(0, 1), (2, 3), (1, 3), (2, 0)]:
                goal = "".join(want[order[i]] for i in pair) if want else "outside"
                opts = rng.sample(CHOICES, len(CHOICES))
                state, item = question(text, registered, pair, opts)
                rows[goal].append(
                    {
                        "state": json.dumps(state, ensure_ascii=False),
                        "questions": [{**item, "gold": opts.index(goal)}],
                    }
                )
    sampled = [item for key in CHOICES for item in rng.sample(rows[key], 32)]
    rng.shuffle(sampled)
    held = [dict(case, suite="archive") for case in json.loads(archive.read_text(encoding="utf-8"))]
    for _ in range(3):
        names = rng.sample(HELD_NAMES, 4)
        order = rng.sample(range(4), 4)
        for kind, text, want in prompts(names, True):
            held.append(
                dict(
                    suite="new",
                    kind=kind,
                    text=text,
                    names=[names[i] for i in order],
                    want="".join(want[i] for i in order) if want else None,
                )
            )
    assert texts.isdisjoint(row["text"] for row in held)
    assert not set(TRAIN_NAMES).intersection(name for row in held for name in row["names"])
    data = root / "data"
    data.mkdir()
    train = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sampled).encode()
    frozen = json.dumps(held, sort_keys=True, ensure_ascii=False).encode()
    (data / "train.jsonl").write_bytes(train)
    for split in ("test", "validation"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "held.private.json").write_bytes(frozen)
    design = dict(
        steps=80,
        train=hashlib.sha256(train).hexdigest(),
        held=hashlib.sha256(frozen).hexdigest(),
        no_overlap=True,
        training_rows=len(sampled),
        held_cases=len(held),
        archive=len(held) - 42,
    )
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(make(args.root, args.archive)))
