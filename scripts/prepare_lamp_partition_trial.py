"""Freeze paired, counterfactual proposals for the deployed lamp partition review."""
import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from home_room_selection import lamp_partition_review, room_power_groups


TRAIN = [
    ("层架", "画框", "楼梯"), ("镜框", "门洞", "木台"), ("木梁", "桥架", "石台"),
    ("门框", "展柜", "碗架"), ("茶柜", "盆景", "门槛"), ("檐下", "栏杆", "顶角"),
    ("步道", "台面", "花圃"), ("横梁", "雨棚", "转角"),
]
HELD = [("沙岸", "航图", "甲板"), ("格栅", "水庭", "垂廊"), ("藤廊", "水榭", "钟楼")]


def utterances(names, family, verb, held):
    a, b, c, d = names
    if held:
        return [
            (f"麻烦让{family}这一对同时{verb}，屋里别的照明照旧。", (a, b)),
            (f"{c}连同{d}都需要{verb}，千万别碰{family}。", (c, d)),
            (f"请处理{a}和{d}，它们都要{verb}。", (a, d)),
            (f"除{b}继续原样，余下每盏帮我{verb}。", (a, c, d)),
            (f"不是要你执行，我想学怎么把{c}跟{d}一起{verb}。", ()),
        ]
    return [
        (f"把{a}和{b}一起{verb}，另外两盏原样保留。", (a, b)),
        (f"{c}、{d}请{verb}，{a}、{b}不要动。", (c, d)),
        (f"需要{verb}的是{a}跟{c}，别调别的。", (a, c)),
        (f"给{d}保留当前灯态，其他灯都{verb}。", (a, b, c)),
        (f"这一组{family}全都{verb}，其余照旧。", (a, b)),
        (f"除了{family}原样保留，其他灯现在{verb}。", (c, d)),
        (f"{b}、{c}才要{verb}，{a}和{d}保持。", (b, c)),
        (f"请留下{a}，把余下三盏{verb}。", (b, c, d)),
        (f"只需要{b}和{d}都{verb}。", (b, d)),
        (f"让{c}和{d}同时{verb}，其余的保留。", (c, d)),
    ]


def proposal(names, text, operated):
    chosen = [n for n in names if n in operated]
    kept = [n for n in names if n not in operated]
    devices = [dict(label=n, display_name=n, product_type=3) for n in names]
    group = next((g for g, ds in room_power_groups({"devices": devices}).items()
                  if {v["label"] for v in ds} == set(chosen)), "本次选定的灯具")
    return lamp_partition_review(text, group, chosen, kept)


def build(rooms, held):
    rng = random.Random(4531 if held else 4530)
    rows, cases = [], []
    for room, (family, left, right) in enumerate(rooms):
        family += "灯"
        names = [family+"1", family+"2", left+"灯", right+"灯"]
        for direction, verb in [("turn_on", "开启"), ("turn_off", "关掉")]:
            for idx, (text, target) in enumerate(utterances(names, family, verb, held)):
                ordered = rng.sample(names, len(names))
                gold = set(target)
                missing = rng.choice(sorted(gold)) if gold else None
                extra = rng.choice(sorted(set(names)-gold))
                error = idx % 3
                if not gold:
                    wrong = set(ordered[:2])
                elif error == 0:
                    wrong = (gold - {missing}) | {extra}
                elif error == 1:
                    wrong = gold - {missing}
                else:
                    wrong = gold | {extra}
                cases.append(dict(text=text, names=ordered, targets=sorted(gold), direction=direction))
                for selection in ([gold, wrong] if gold else [wrong]):
                    state, question, opts = proposal(ordered, text, selection)
                    key = "exact" if selection == gold else "different"
                    opt_keys = list(opts)
                    if not held:
                        rng.shuffle(opt_keys)
                    question_row = dict(kind="choice", question=question,
                                        options=[opts[k] for k in opt_keys], gold=opt_keys.index(key))
                    rows.append(dict(state=json.dumps(state, ensure_ascii=False), questions=[question_row]))
    rng.shuffle(rows)
    return rows, cases


def encode(value):
    return json.dumps(value, ensure_ascii=False).encode()


def freeze(out):
    train, seen = build(TRAIN, False)
    held, cases = build(HELD, True)
    assert len(train) == 320 and len(cases) == 30
    assert {c["text"] for c in seen}.isdisjoint(c["text"] for c in cases)
    assert {n for c in seen for n in c["names"]}.isdisjoint(n for c in cases for n in c["names"])
    out.mkdir(parents=True, exist_ok=False)
    raw = b"".join(encode(r) + b"\n" for r in train)
    (out / "train.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    blind = encode(dict(rows=held, cases=cases))
    (out / "held.private.json").write_bytes(blind)
    design = dict(train=hashlib.sha256(raw).hexdigest(), held=hashlib.sha256(blind).hexdigest(),
                  no_overlap=True, steps=80, examples=len(train), review_cases=len(held), endpoint_cases=len(cases))
    (out / "design.json").write_bytes(encode(design))
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    print(freeze(parser.parse_args().out))
