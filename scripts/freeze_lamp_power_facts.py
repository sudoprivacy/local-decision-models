"""Prepare balanced, synthetic binary supervision and lock evaluation before training."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from compare_lamp_pair_layouts import cases
from freeze_lamp_pair_power import TRAIN_NAMES, prompts
from score_lamp_power_facts import questions


def make(original, root):
    rng = random.Random(126_12_15)
    bank = defaultdict(list)
    seen = set()
    for _ in range(100):
        names = rng.sample(TRAIN_NAMES, 4)
        room = rng.sample(names, 4)
        a, b, c, d = names
        extra = [
            ("opposite", f"{a}开、{b}关，{c}与{d}保留。", "+-.."),
            ("opposite", f"{a}关、{b}开，{c}与{d}保留。", "-+.."),
            ("opposite", f"{c}给我关了；顺便开一下{d}。", "..-+"),
            ("opposite", f"{c}给我开了；顺便关一下{d}。", "..+-"),
            ("quote", f"请翻译成英文：{a}开、{b}关。", None),
            ("mixed-other", f"{a}开、{b}关，顺手帮我调一下窗帘。", None),
            ("uniform", f"{b}和{c}开着，别动另外两盏。", ".++."),
        ]
        for _, text, want in prompts(names, False) + extra:
            key = (text, tuple(room))
            if key in seen:
                continue
            seen.add(key)
            goals = [want[names.index(name)] if want else "." for name in room]
            targets = [want is not None]
            for g in goals:
                targets.extend((g == "+", g == "-"))
            for i, ((state, q), label) in enumerate(zip(questions(text, room), targets, strict=True)):
                typ = "execution" if i == 0 else ("on" if i % 2 == 1 else "off")
                bank[typ, label].append(
                    {
                        "state": json.dumps(state, ensure_ascii=False),
                        "questions": [
                            {"kind": "noul", "question": q, "options": ["false", "true"], "gold": int(label)}
                        ],
                    }
                )
    rows = []
    for typ, size in (("execution", 40), ("on", 60), ("off", 60)):
        for label in (False, True):
            rows.extend(rng.sample(bank[typ, label], size))
    rng.shuffle(rows)
    held = cases(original)
    assert {row["text"] for row in held}.isdisjoint(text for text, _ in seen)
    assert set(TRAIN_NAMES).isdisjoint(name for row in held for name in row["names"])
    root.mkdir(exist_ok=True)
    data = root / "data"
    data.mkdir()
    train = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    test = json.dumps(held, ensure_ascii=False, sort_keys=True).encode()
    (data / "train.jsonl").write_bytes(train)
    for split in ("test", "validation"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "held.private.json").write_bytes(test)
    design = dict(
        steps=80,
        train=hashlib.sha256(train).hexdigest(),
        held=hashlib.sha256(test).hexdigest(),
        train_rows=len(rows),
        test_cases=len(held),
        no_overlap=True,
    )
    (root / "design.json").write_text(json.dumps(design))
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_dir", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(make(args.prior_dir, args.destination)))
