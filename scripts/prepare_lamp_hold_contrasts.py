"""Freeze room-dependent power instructions and explicit prohibitions for the joint 9B."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from joint_lamp_decision import ballot, supervised


TRAIN = [
    ("壁灯", ("壁灯1", "柜灯", "角灯", "壁灯2")),
    ("吊灯", ("吊灯东侧", "吊灯西侧", "灯带", "台灯")),
    ("灯带", ("床头灯", "灯带左", "灯带右")),
    ("筒灯", ("顶灯", "筒灯甲", "筒灯乙", "玄关灯", "筒灯丙")),
    ("灯带", ("橱柜灯带", "门楣灯", "地脚灯带", "壁灯")),
    ("射灯", ("射灯2", "书灯", "夜灯", "射灯1")),
    ("壁灯", ("壁灯甲", "筒灯", "壁灯乙")),
    ("吊灯", ("书桌灯", "吊灯1", "吊灯2", "廊灯")),
]
TEST = [
    ("灯带", ("过道灯带", "圆灯", "书架灯带", "格栅灯")),
    ("筒灯", ("窗灯", "筒灯3", "筒灯1")),
    ("射灯", ("画框射灯", "立灯", "书柜灯", "地灯", "花架射灯")),
]


def cases(room, *, held):
    family, names = room
    selected = [i for i, name in enumerate(names) if family in name]
    excluded = next(i for i, name in enumerate(names) if family not in name)
    name = names[excluded]
    all_lamps = tuple(range(len(names)))
    others = [i for i in all_lamps if i != excluded]
    if held:
        examples = [
            ("屋里任何一盏都别去开", 2, "", ()),
            ("不要替我熄任何灯", 2, "", ()),
            (f"暂时禁止开启任一{family}", 2, "", ()),
            (f"这些{family}你都别关", 2, "", ()),
            (f"别去开启{name}，也不要做别的操作", 2, "", ()),
            ("我想知道怎样一键全关", 2, "", ()),
            (f"解释一下‘熄掉全部{family}’", 2, "", ()),
            ("等我发下一条消息再把屋里的灯全开", 1, "", ()),
            (f"请调低每盏{family}的亮度", 3, "", ()),
            (f"让{name}亮起来，还要让遮光帘落下", 3, "", ()),
            ("全屋现在都要点亮", 0, "+", all_lamps),
            ("房间的照明请全部熄灭", 0, "-", all_lamps),
            (f"请开启这里全部的{family}", 0, "+", selected),
            (f"把此处所有{family}都熄灭", 0, "-", selected),
            (f"所有的{family}要亮，别去开别的灯", 0, "+", selected),
            (f"只要{family}全关就行了", 0, "-", selected),
            (f"除{name}照旧外，其余请全亮", 0, "+", others),
            (f"给{name}留下原状态，再把其他照明都关掉", 0, "-", others),
            (f"别动{name}。需要开的只有余下的灯", 0, "+", others),
            (f"请打开{name}，其余的先维持", 0, "+", (excluded,)),
        ]
    else:
        examples = [
            ("不要去开屋里任何灯", 2, "", ()),
            ("这一屋子灯都不许开", 2, "", ()),
            ("这些灯统统别去关", 2, "", ()),
            ("暂且不要把灯统统点亮", 2, "", ()),
            (f"所有的{family}都别打开", 2, "", ()),
            (f"请别关掉这里任何一盏{family}", 2, "", ()),
            (f"{name}千万别去关", 2, "", ()),
            (f"禁止开启{name}，别做任何变化", 2, "", ()),
            (f"怎么关掉全部{family}呢", 2, "", ()),
            (f"教我怎样开启这里每盏{family}", 2, "", ()),
            (f"把「关闭{name}」抄给我", 2, "", ()),
            ("怎样才能把房间灯全开", 2, "", ()),
            (f"过会儿再去开所有的{family}", 1, "", ()),
            ("以后我出门时才熄灭全屋照明", 1, "", ()),
            (f"把{name}调成暖光", 3, "", ()),
            (f"全部{family}调暗一些", 3, "", ()),
            ("屋内灯具统统打开", 0, "+", all_lamps),
            ("屋内灯具统统关闭", 0, "-", all_lamps),
            (f"点亮所有{family}", 0, "+", selected),
            (f"熄掉所有{family}", 0, "-", selected),
            (f"所有{family}需要开起来", 0, "+", selected),
            (f"把所有的{family}关了", 0, "-", selected),
            (f"只亮{family}，其他不要动", 0, "+", selected),
            (f"请把{family}统统关掉，其他的照旧", 0, "-", selected),
            (f"不要去关闭{name}，把其余灯关掉", 0, "-", others),
            (f"不要去打开{name}，把其余灯打开", 0, "+", others),
            (f"{name}留在原状，其他所有灯打开", 0, "+", others),
            (f"{name}别动，剩余全部熄掉", 0, "-", others),
            (f"就让{name}亮起来，其他照旧", 0, "+", (excluded,)),
            (f"单独关掉{name}，别动其他灯", 0, "-", (excluded,)),
        ]
    for text, scope, sign, members in examples:
        goals = "".join(sign if i in members else "." for i in all_lamps) if scope == 0 else None
        yield {
            "text": text,
            "names": list(names),
            "kind": "power" if scope == 0 else f"defer{scope}",
            "scope": scope,
            "want": goals,
            "suite": "transfer",
        }


def full_labels(text, names, scope, goals):
    scope_row = supervised(text, names, scope, goals)
    if scope == 0:
        return scope_row
    # A request to explain, postpone or withhold supplies no immediate power goal on any lamp.
    row = ballot(text, names)
    row["questions"][0] = scope_row["questions"][0]
    for question in row["questions"][1:]:
        question["gold"] = 0
    return row


def freeze(prior_held, prior_train):
    rng = random.Random(137)
    held = [*prior_held, *(case for room in TEST for case in cases(room, held=True))]
    unavailable = {r["text"] for r in held}

    def encode(x):
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))

    samples = {}
    for room in TRAIN:
        for case in cases(room, held=False):
            names, goals = case["names"], case["want"]
            if case["text"] in unavailable:
                raise ValueError("Training text overlaps held requests")
            for order in [list(range(len(names))), rng.sample(range(len(names)), len(names))]:
                row = full_labels(
                    case["text"],
                    [names[i] for i in order],
                    case["scope"],
                    "".join(goals[i] for i in order) if goals else None,
                )
                samples[encode(row)] = row
    prior = list(prior_train)
    rng.shuffle(prior)
    for row in prior[:150]:
        state = json.loads(row["state"])
        if state["员工原话"] in unavailable:
            raise ValueError("Replay text overlaps held requests")
        if row["questions"][0]["gold"] != 0:
            row = full_labels(
                state["员工原话"], state["可直接开关的房间灯具"], row["questions"][0]["gold"], None
            )
        samples.setdefault(encode(row), row)
    train = list(samples.values())
    rng.shuffle(train)
    return held, train


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    held, train = freeze(
        json.loads((args.prior / "held.private.json").read_bytes()),
        [json.loads(line) for line in (args.prior / "train.jsonl").read_bytes().splitlines()],
    )
    blobs = {
        "held.private.json": json.dumps(held, ensure_ascii=False).encode(),
        "train.jsonl": b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in train),
    }
    manifest = {
        "held": hashlib.sha256(blobs["held.private.json"]).hexdigest(),
        "train": hashlib.sha256(blobs["train.jsonl"]).hexdigest(),
        "no_overlap": True,
        "steps": 96,
        "samples": len(held),
        "training_rows": len(train),
    }
    blobs["design.json"] = json.dumps(manifest).encode()
    for name, data in blobs.items():
        with (args.output / name).open("xb") as out:
            out.write(data)
    print(json.dumps(manifest))
