"""Freeze synthetic recipient/setting questions and an independently phrased holdout."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from home_lamp_member_setting import KEEP, OUTSIDE, assemble_member_plan, member_questions

TRAIN = ("烘焙灯", "读图灯", "琴架灯", "长柜灯", "排练灯", "楼梯灯", "模型台灯", "针线灯")
TEST = ("冬园灯", "石亭灯", "鱼池灯", "画廊灯", "角柜灯", "拱门灯", "溪岸灯", "舞台灯")
KINDS = (
    "pair",
    "preserve",
    "history",
    "three",
    "four",
    "except",
    "extra",
    "quote",
    "later",
    "relative",
    "same",
    "ambiguous",
)


def example(rng, kind, held):
    names = rng.sample(TEST if held else TRAIN, 4)
    a, b, c, d = names
    low, high = rng.sample((26, 37, 48, 59, 61, 74, 82, 93) if held else (12, 23, 34, 45, 56, 67, 78, 89), 2)
    bit = rng.choice(["on", "off"])
    op = {"on": "点亮", "off": "熄灭"}[bit] if held else {"on": "打开", "off": "关闭"}[bit]
    other = "off" if bit == "on" else "on"
    opp = {"on": "打开", "off": "关上"}[other]
    words = {
        "pair": (
            f"{a}要{low}%的亮度，{op}{b}，{c}不要动。",
            f"{c}留原样；请{op}{b}，而{a}调到{low}%。",
            [low, bit, KEEP, KEEP],
        ),
        "preserve": (
            f"把{a}设成{low}%，{b}别碰。",
            f"{b}维持它本来的样子就行，动的只有{a}，亮度给它{low}%。",
            [low, KEEP, KEEP, KEEP],
        ),
        "history": (
            f"{a}目前{high}%，现在改成{low}%，并{op}{b}。",
            f"别拿{a}先前的{high}%当目标，我想要{low}%；另外把{b}{op}。",
            [low, bit, KEEP, KEEP],
        ),
        "three": (
            f"{a}改到{low}%，{op}{b}，再{opp}{c}。",
            f"{c}得{opp}，{b}得{op}，最后给{a}留{low}%亮度。",
            [low, bit, other, KEEP],
        ),
        "four": (
            f"{a}改{low}%，{b}改{high}%，{op}{c}，{opp}{d}。",
            f"四处一起改：{d}{opp}、{b}用{high}%、{c}{op}、{a}用{low}%。",
            [low, high, bit, other],
        ),
        "except": (
            f"除{b}保持原样外，其余灯全部{op}。",
            f"{b}不用管，剩下的三盏都给我{op}。",
            [bit, KEEP, bit, bit],
        ),
        "extra": (
            f"把{a}设到{low}%，{op}{b}，窗帘也得拉开。",
            f"我要整套一起做：拉上帘子、{op}{b}，还有{a}的亮度{low}%。",
            None,
        ),
        "quote": (
            f"把“{op}{b}，{a}调到{low}%”写进说明书。",
            f"要是想{op}{b}并让{a}有{low}%亮度，具体怎么跟助手说？",
            None,
        ),
        "later": (
            f"等明天再{op}{b}，把{a}设为{low}%。",
            f"先照旧。下一次开会才要{a}亮度{low}%并把{b}{op}。",
            None,
        ),
        "relative": (
            f"{a}在原亮度上增加{low}个百分点，{op}{b}。",
            f"{op}{b}，并在现有基础上给{a}多加{low}个百分点。",
            None,
        ),
        "same": (
            f"{op}{a}，随后把同一盏的亮度也设到{low}%。",
            f"{a}既要{op}，亮度又要调成{low}%，两个设置都要。",
            None,
        ),
        "ambiguous": (
            f"在{a}和{b}里面挑我指的那盏设到{low}%。",
            f"{a}、{b}，我说的那一个亮度取{low}%，你知道是哪个吗？",
            None,
        ),
    }
    train, test, choices = words[kind]
    order = rng.sample(range(4), 4)
    devices = [dict(label=f"L{i + 1}", display_name=names[i], product_type=3, online=True) for i in order]
    values = [low, high] if kind in ("history", "four") else [] if kind == "except" else [low]
    room = {
        "devices": devices,
        "brightness_request": {"amounts": [{"value": n} for n in rng.sample(values, len(values))]},
    }
    desired = {f"L{i + 1}": choice for i, choice in enumerate(choices or [OUTSIDE] * 4)}
    return dict(
        text=test if held else train, room=room, expected=assemble_member_plan(desired), kind=kind
    ), desired


def prepare(dest):
    dest.mkdir(exist_ok=True)
    data = dest / "data"
    data.mkdir()
    rng = random.Random(931214)
    bank = defaultdict(list)
    texts = set()
    for _ in range(16):
        for kind in KINDS:
            row, desired = example(rng, kind, False)
            if row["text"] in texts:
                continue
            texts.add(row["text"])
            for label, state, question, choices in member_questions(row["text"], row["room"]):
                goal = desired[label]
                order = rng.sample(list(choices), len(choices))
                key = "brightness" if type(goal) is int else goal
                bank[key].append(
                    dict(
                        state=json.dumps(state, ensure_ascii=False),
                        questions=[
                            dict(
                                kind="choice",
                                question=question,
                                options=[choices[k] for k in order],
                                gold=order.index(goal),
                            )
                        ],
                    )
                )
    rows = []
    for category in (KEEP, "on", "off", "brightness", OUTSIDE):
        pool = bank[category]
        rows.extend(rng.sample(pool, min(64, len(pool))))
    rng.shuffle(rows)
    hold = []
    rng = random.Random(931215)
    for _ in range(4):
        for kind in KINDS:
            rec, _ = example(rng, kind, True)
            hold.append(rec)
    assert len({r["text"] for r in hold}) == len(hold) and texts.isdisjoint(r["text"] for r in hold)
    wire = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    frozen = json.dumps(hold, sort_keys=True, ensure_ascii=False).encode()
    (data / "train.jsonl").write_bytes(wire)
    for split in ("test", "validation"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (dest / "held.private.json").write_bytes(frozen)
    manifest = dict(
        steps=80,
        train=hashlib.sha256(wire).hexdigest(),
        held=hashlib.sha256(frozen).hexdigest(),
        no_overlap=True,
        train_rows=len(rows),
        train_turns=len({json.loads(r["state"])["员工原话"] for r in rows}),
        held_turns=len(hold),
        held_categories=len(KINDS),
    )
    (dest / "design.json").write_text(json.dumps(manifest))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(json.dumps(prepare(parser.parse_args().destination)))
