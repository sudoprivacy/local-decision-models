"""Prepare reproducible synthetic per-lamp supervision using an existing frozen evaluation set."""
import argparse
import json
import random
from pathlib import Path

from joint_lamp_decision import supervised


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


ROOMS = [
    ['接待区灯带1', '阅读灯', '接待区灯带2', '展示灯'],
    ['门厅筒灯1', '壁灯', '门厅筒灯2', '落地灯'],
    ['书房射灯1', '台灯', '书房射灯2', '吸顶灯'],
    ['床头灯1', '餐桌灯', '床头灯2', '廊灯'],
    ['橱柜灯带1', '柜门灯', '橱柜灯带2', '台面灯'],
    ['走廊壁灯1', '门灯', '走廊壁灯2', '镜灯'],
]


def examples(group):
    a, b, c, d = group
    fam = a[:-1]
    return [
        ('这会儿把每一盏都点亮', '++++', 0),
        ('房间里的照明全都熄掉', '----', 0),
        (f'把所有{fam}点亮，房间其余照旧', '+.+.', 0),
        (f'把这两盏{fam}全熄了', '-.-.', 0),
        (f'只给{a}和{c}通电，其他维持原状', '+.+.', 0),
        (f'让{b}和{d}都熄灭', '.-.-', 0),
        (f'除{b}外，其余照明现在都开起来', '+.++', 0),
        (f'{d}保持原样，把剩下每盏都打开', '+++.', 0),
        (f'留下{a}，将其余几盏全关', '.---', 0),
        (f'{b}、{d}留下，别的都关掉', '-.-.', 0),
        (f'别开{b}，其他灯打开', '+.++', 0),
        (f'不用动{a}，其他全部点亮', '.+++', 0),
        (f'把所有{fam}关上，不涉及{b}', '-.-.', 0),
        (f'只开其中的{d}', '...+', 0),
        (f'请保持{b}原态，让另三盏熄灭', '-.--', 0),
        ('灯都别点亮，保持现在这样', None, 2),
        ('全部不要熄，先什么也别改', None, 2),
        ('这回屋里每一盏都别开', None, 2),
        (f'不要打开这两盏{fam}', None, 2),
        (f'先别关{b}，也不必动其他灯', None, 2),
        (f'怎么才能一次打开这两盏{fam}？', None, 2),
        (f'我想让你写一份如何熄灭{d}的教程', None, 2),
        (f'原样抄写“把所有的{fam}都点亮”', None, 2),
        ('如果全屋都关会怎么样，先讲清楚', None, 2),
        ('用短信告诉我怎么打开全屋的灯', None, 2),
        (f'要是{d}以后亮了，再关其他灯', None, 1),
        (f'等晚上再把{a}和{c}打开', None, 1),
        (f'把{fam}调暗并关掉{d}', None, 3),
        (f'点亮{b}，同时拉上帘子', None, 3),
        ('现在把屋里所有灯的色温调高', None, 3),
    ]


def build(prior, held):
    held_text = {case["text"] for case in held}
    rng = random.Random(136)
    unique = {}
    for group in ROOMS:
        for text, goals, scope in examples(group):
            if text in held_text:
                raise ValueError("Training request already held for evaluation")
            for order in [list(range(4)), rng.sample(range(4), 4)]:
                names = [group[k] for k in order]
                values = "".join(goals[k] for k in order) if goals else None
                row = supervised(text, names, scope, values)
                unique[encode(row)] = row
    replay = list(prior)
    rng.shuffle(replay)
    for row in replay[:120]:
        if json.loads(row["state"])["员工原话"] in held_text:
            raise ValueError("Replay overlaps frozen evaluation requests")
        unique.setdefault(encode(row), row)
    rows = list(unique.values())
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", required=True, type=Path)
    cli.add_argument("--held", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    prior = [json.loads(line) for line in args.prior.read_bytes().splitlines()]
    rows = build(prior, json.loads(args.held.read_bytes()))
    with args.output.open("x", encoding="utf8", newline="\r\n") as out:
        for row in rows:
            out.write(encode(row) + "\n")
