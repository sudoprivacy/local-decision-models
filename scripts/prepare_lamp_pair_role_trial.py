"""Build synthetic paired membership rows and freeze held rooms before fitting."""
import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from home_lamp_pair_roles import questions


TRAIN = [("灯槽", "书桌", "侧台"), ("拱廊", "织架", "棋室"), ("拐角", "壁龛", "茶台"),
         ("挂画", "边桌", "酒柜"), ("顶棚", "立柱", "亭台"), ("展厅", "凹槽", "盆栽"),
         ("长桥", "廊道", "门洞"), ("餐区", "置物架", "栏边")]
HELD = [("画眉", "雪松", "雾台"), ("石阶", "圆窗", "铜炉"), ("琴架", "竹影", "砚台")]


def examples(names, family, verb, held):
    a, b, c, d = names[0], names[1], names[2], names[-1]
    if held:
        return [
            (f"请让{family}这一对一起{verb}，其余的按现在这样就好。", {a, b}),
            (f"无需调整{b}，屋内剩下每盏都要{verb}。", set(names) - {b}),
            (f"只让{a}跟{d}{verb}，其他一律别碰。", {a, d}),
            (f"{a}和{c}分开处理，前一个保持，后一个{verb}。", {c}),
            (f"给全屋照明统一{verb}。", set(names)),
            (f"客户在问怎样让{c}和{d}{verb}，我想听个解释。", None),
        ]
    return [
        (f"把{a}、{c}都{verb}，其余原样。", {a, c}),
        (f"{family}全部{verb}，别去动其他灯。", {a, b}),
        (f"{a}和{b}保持，剩下的灯都{verb}。", set(names) - {a, b}),
        (f"{b}保留原来状态，除此之外全{verb}。", set(names) - {b}),
        (f"请让{d}{verb}，别的保留。", {d}),
        (f"给{b}和{c}一起{verb}，不必碰其他灯。", {b, c}),
        (f"{a}和{b}说的是两盏灯，前者{verb}，后者留下。", {a}),
        (f"每盏都{verb}，无一例外。", set(names)),
        (f"下周再把{d}{verb}，现在不要操作。", None),
        (f"告诉我怎么把{a}和{c}{verb}。", None),
    ]


def rows(rooms, held):
    rng = random.Random(4717 if held else 4711)
    all_rows, cases = [], []
    for ri, (stem, left, right) in enumerate(rooms):
        family = stem + "灯"
        names = [family + "1", family + "2", left + "灯", right + "灯"]
        if ri % 3 == 0:
            names.pop()
        if held and ri == 2:
            names.append("窗格灯")
        verbs = ("打开", "熄灭") if held else ("开启", "关掉")
        # Assign both directions across rooms and templates without duplicating the split.
        for i, (text, targets) in enumerate(examples(names, family, "{verb}", held)):
            direction = (i + ri) % 2
            text = text.format(verb=verbs[direction])
            order = rng.sample(names, len(names))
            cases.append(dict(room=ri, text=text, names=order, targets=sorted(targets or ()),
                              direction=("turn_on", "turn_off")[direction]))
            for qi, (state, prompt, options) in enumerate(questions(text, order, {n: n for n in order})):
                offset = 2 * (qi // 2)
                pair = order[offset:offset + 2]
                role_members = targets if qi % 2 == 0 or targets is None else set(order) - targets
                gold = None if role_members is None else tuple(n for n in pair if n in role_members)
                keys = list(options)
                if not held:
                    rng.shuffle(keys)
                all_rows.append(dict(state=json.dumps(state, ensure_ascii=False), questions=[
                    dict(kind="choice", question=prompt, options=[options[k] for k in keys], gold=keys.index(gold))]))
    rng.shuffle(all_rows)
    return all_rows, cases


def freeze(out):
    train, seen = rows(TRAIN, False)
    _, held = rows(HELD, True)
    assert len(train) == 320 and len(held) == 18
    assert {c["text"] for c in seen}.isdisjoint(c["text"] for c in held)
    assert {n for c in seen for n in c["names"]}.isdisjoint(n for c in held for n in c["names"])
    raw = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in train)
    blind = json.dumps(held, ensure_ascii=False).encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / "train.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    (out / "held.private.json").write_bytes(blind)
    design = dict(train=hashlib.sha256(raw).hexdigest(), held=hashlib.sha256(blind).hexdigest(),
                  examples=len(train), steps=80, held_cases=len(held), no_overlap=True)
    (out / "design.json").write_text(json.dumps(design), encoding="utf8")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    print(freeze(parser.parse_args().out))
