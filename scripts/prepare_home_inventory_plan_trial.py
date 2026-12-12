"""Build a bounded synthetic LoRA data set for complete lamp and curtain requests."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from home_inventory_plan import axes, coverage_question, curtain_goal_question


ROOMS = [
    ("云纹灯", "地台灯", "檐口灯"), ("方格灯", "圆桌灯", "台沿灯"),
    ("帆形灯", "角柜灯", "木框灯"), ("陶纹灯", "长凳灯", "照画灯"),
    ("雾纹灯", "短廊灯", "地脚灯"), ("弧形灯", "顶台灯", "凹槽灯"),
    ("纸雕灯", "地柜灯", "门角灯"), ("菱格灯", "窗边灯", "矮桌灯"),
]


def examples(names, family):
    a, b, c, d = names
    for power, v in ((True, "打开"), (False, "熄掉")):
        for pos, move in ((0, "把帘布严严实实合拢"), (50, "窗帘留在半开处"), (100, "把帘布彻底拉开")):
            yield f"{move}，同时{v}两盏{family}。", [a,c], power, pos, "supported"
            yield f"{b}、{d}都要{v}，窗帘这边请{move}。", [b,d], power, pos, "supported"
            yield f"{b}的电源照旧，其余照明都{v}，另外{move}。", [a,c,d], power, pos, "supported"
            yield f"{v}全部照明，然后{move}。", names, power, pos, "supported"
            yield f"{move}，还要{v}{d}。", [d], power, pos, "supported"
            yield f"帘布的事情先放放，现在就{v}{a}和{d}。", [a,d], power, None, "supported"
            yield f"不用{v}{a}和{c}，{move}就行。", [], None, pos, "supported"
            yield f"{move}，再将墙上的风机调到二档。", [], None, pos, "missing"
            yield f"{v}{a}跟{d}，还要启动抽湿机。", [a,d], power, None, "missing"
            yield f"{v}所有照明，同时让冷气机降两度。", names, power, None, "missing"
            yield f"{v}{a}，把{b}调暖一些，{move}。", [a], power, pos, "missing"
            yield f"{v}{b}，帘子到四成处。", [b], power, "other", "missing"
            yield f"只把{a}和{d}的色温调到三千K。", [], None, None, "missing"
            yield f"在纸上列出怎么{v}{b}然后{move}。", [], None, None, "defer"
            yield f"周末才需要{v}整屋的灯。", [], None, None, "defer"
            yield f"先暂停之前说的{move}和{v}{a}。", [], None, None, "defer"


def build(root, holdfile):
    rnd = random.Random(2026121304)
    held = json.loads(holdfile.read_text(encoding="utf8"))
    reserved = set(held["utterances"])
    pools = {k: {"supported": [], "missing": [], "defer": []} for k in ("mask", "action", "motor", "coverage")}
    train_texts = set()
    for family, left, right in ROOMS:
        names = [family+"1", left, family+"2", right]
        if set(names) & set(held["names"]):
            raise ValueError("Held-out room name reused")
        seen = set()
        for raw, targets, power, pos, covered in examples(names, family):
            if raw in seen:
                continue
            if raw in reserved:
                raise ValueError("Held-out utterance reused")
            seen.add(raw)
            train_texts.add(raw)
            lights = {k:k for k in rnd.sample(names, len(names))}
            mask, act = axes(raw, lights, "帘布", False)
            specs = [("mask", mask, tuple(sorted(targets))),
                     ("action", act, (power,pos) if covered == "supported" else None),
                     ("motor", curtain_goal_question(raw,lights,"帘布",False), pos),
                     ("coverage", coverage_question(raw,lights,"帘布",False), covered)]
            for key, (state, question, options), gold in specs:
                choices = rnd.sample(list(options), len(options))
                pools[key][covered].append({"state": json.dumps(state,ensure_ascii=False), "questions":[
                    {"kind":"choice","question":question,"options":[options[k] for k in choices],"gold":choices.index(gold)}]})
    allocation = {"mask": (60,16,4), "action": (60,18,6), "motor": (56,16,4), "coverage": (36,32,12)}
    rows = []
    for key, counts in allocation.items():
        for category, n in zip(("supported","missing","defer"), counts, strict=True):
            rows.extend(rnd.sample(pools[key][category], n))
    rnd.shuffle(rows)
    assert len(rows) == 320
    out = root/"data"
    out.mkdir(exist_ok=False)
    data = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    (out/"train.jsonl").write_bytes(data)
    for split in ("validation","test"):
        (out/f"{split}.jsonl").write_bytes(b"")
    held_bytes = holdfile.read_bytes()
    (root/"held.private.json").write_bytes(held_bytes)
    (root/"design.json").write_text(json.dumps({"steps":80,"rows":len(rows),"rooms":len(ROOMS),"no_overlap":True,
        "allocation":allocation,"distinct_source_texts":len(train_texts),"train":hashlib.sha256(data).hexdigest(),
        "held":hashlib.sha256(held_bytes).hexdigest()}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("holdfile",type=Path)
    args=parser.parse_args()
    build(args.root,args.holdfile)
