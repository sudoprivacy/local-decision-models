"""Create balanced synthetic counterfactuals for keeping, setting and excluding lamps."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from joint_lamp_decision import supervised


ROOMS = (
    ("展台轮廓灯", ("展台轮廓灯甲", "试衣灯", "台面灯", "展台轮廓灯乙")),
    ("槽灯", ("格架灯", "槽灯左", "槽灯中", "檐口灯", "槽灯右")),
    ("屏边灯", ("屏边灯上", "标本灯", "屏边灯下")),
    ("檐灯", ("檐灯3", "画廊灯", "陈列灯", "檐灯4")),
)


def contrasts(family, names):
    included = {i for i, n in enumerate(names) if family in n}
    all_ids = set(range(len(names)))
    other = min(all_ids - included)
    ref = names[other]
    for change, sign, destination in (("点亮", "+", "开着"), ("熄灭", "-", "关着")):
        for text, targets in (
            (f"把全部照明都{change}，{ref}和这些{family}也包括在内。", all_ids),
            (f"现在{change}房间所有灯，像{ref}、{names[min(included)]}这些都算。", all_ids),
            (f"清单内的{family}都要{destination}。", included),
            (f"请让{family}全都{destination}，其余保持它们当前的状态。", included),
            (f"除了{ref}暂时留原样，剩下的设备照明请全部{change}。", all_ids - {other}),
            (f"{ref}先别动，请把剩下的每一盏都{change}。", all_ids - {other}),
            (f"把{family}排除，其它每盏现在都要{destination}。", all_ids - included),
            (f"让{ref}一盏{destination}，其余设备维持。", {other}),
        ):
            yield text, 0, "".join(sign if i in targets else "." for i in range(len(names)))
        opposite = "-" if sign == "+" else "+"
        mixed = "".join(sign if i in included else opposite if i == other else "." for i in range(len(names)))
        yield f"所有{family}需要{destination}，{ref}则要{'开启' if opposite == '+' else '关掉'}。", 0, mixed
        yield f"请勿替我{change}任何一盏{family}，就按当前状态保持。", 2, None
        yield f"连{ref}都先不要{change}，其余同样先别动。", 2, None
        yield f"你能讲解{change}全部{family}的操作步骤吗？", 2, None
        yield f"把‘{change}{ref}’记进交班说明就好。", 2, None
        yield f"待我下回值班时才{change}所有{family}。", 1, None
    yield f"把{ref}的色温改成暖白并把{family}开起来。", 3, None
    yield f"窗帘落下来以后，把{ref}调到三成亮度。", 3, None


def freeze(held, prior, seed=140):
    rng = random.Random(seed)
    texts = {c["text"] for c in held}
    held_rooms = {frozenset(c["names"]) for c in held}
    synthetic = []
    for family, names in ROOMS:
        if frozenset(names) in held_rooms:
            raise ValueError("Training room appears in evaluation")
        order = list(range(len(names)))
        for text, scope, goals in contrasts(family, names):
            if text in texts:
                raise ValueError("Training text appears in evaluation")
            rng.shuffle(order)
            synthetic.append(supervised(text, [names[i] for i in order], scope,
                                        "".join(goals[i] for i in order) if goals else None))
    replay = []
    for scope, limit in ((0, 44), (1, 8), (2, 12), (3, 8)):
        pool = [r for r in prior if r["questions"][0]["gold"] == scope
                and json.loads(r["state"])["员工原话"] not in texts]
        replay.extend(rng.sample(pool, limit))
    rows = synthetic + replay
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("held", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    held = args.held.read_bytes()
    rows = freeze(json.loads(held), [json.loads(l) for l in args.replay.read_bytes().splitlines()])
    train = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows)
    for name, data in (("train.jsonl", train), ("held.private.json", held), ("design.json", json.dumps({
        "train": hashlib.sha256(train).hexdigest(), "held": hashlib.sha256(held).hexdigest(),
        "training_rows": len(rows), "samples": len(json.loads(held)), "steps": 48, "no_overlap": True,
    }).encode())):
        with (args.out / name).open("xb") as f:
            f.write(data)
