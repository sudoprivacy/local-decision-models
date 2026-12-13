"""Freeze synthetic target-list examples and disjoint rooms for a LoRA comparison."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from home_room_selection import affected_lamps_question


TRAIN_ROOMS = [
    ("壁洗", "岛台", "门厅"), ("条形", "房梁", "书架"), ("桌缘", "棋台", "北窗"),
    ("地脚", "画廊", "织机"), ("吊线", "雨棚", "瓷柜"), ("窗格", "扶梯", "酒架"),
    ("花槽", "立柜", "暗梁"), ("塔边", "壁柜", "横窗"),
]
TEST_ROOMS = [("沿岸", "长廊", "木雕"), ("角架", "花墙", "炉台"), ("云纹", "雕窗", "绣架")]


def prompts(a, b, family, head, rest, verb, *, held):
    if held:
        return [
            (f"{a}与{b}分开处理：前者{verb}，后者维持。", "a"),
            (f"{a}与{b}分开处理：前者维持，后者{verb}。", "b"),
            (f"不要调整{a}，我的意思是让{b}{verb}。", "b"),
            (f"不要调整{b}，我的意思是让{a}{verb}。", "a"),
            (f"麻烦只让{family}这个系列{verb}。", "family"),
            (f"先给{head}保留现状，除此之外的灯请{verb}。", "rest"),
            (f"只处理{head}，请{verb}它。", "head"),
            (f"这间屋子全部的照明现在都{verb}。", "all"),
            (f"取消刚才的操作，{a}、{b}都不要动。", "none"),
            (f"有人问过怎么让{a}{verb}，你能解释吗？", "none"),
        ]
    return [
        (f"把{a}{verb}，{b}留在原状。", "a"), (f"把{a}留在原状，{b}{verb}。", "b"),
        (f"{a}不用动，实际需要{verb}的是{b}。", "b"),
        (f"{a}才要{verb}，{b}不用动。", "a"),
        (f"{a}、{b}这两组，我要前一组{verb}。", "a"),
        (f"{a}、{b}这两组，我要后一组{verb}。", "b"),
        (f"{b}照旧就行，{a}统一{verb}。", "a"),
        (f"{b}统一{verb}，{a}照旧就行。", "b"),
        (f"就让{family}这一类{verb}。", "family"),
        (f"两盏{family}之外的照明都{verb}，灯有例外。", "not_family"),
        (f"请留下{head}，其余{rest}全都{verb}。", "rest"),
        (f"其余的灯照旧，只把{head}{verb}。", "head"),
        (f"让全屋登记的灯统一{verb}。", "all"), (f"一盏也不落，所有照明都{verb}。", "all"),
        (f"下周再将{a}{verb}，今天维持。", "none"), (f"请复述『把{a}{verb}』这句话。", "none"),
        (f"我只想了解怎样把{b}{verb}。", "none"), (f"把{a}{verb}并调整窗帘高度。", "none"),
        (f"先把{b}{verb}，然后将其中一盏反向操作。", "none"),
        (f"{a}和{b}先都别动。", "none"),
    ]


def examples(rooms, rng, held=False):
    for number, (family, left, right) in enumerate(rooms):
        family += "灯"
        names = [family + "1", family + "2", left + "灯", right + "灯"]
        if number == len(rooms) - 1:
            names.pop()
        # Use both family-vs-others and pairs that cross naming families.
        side = set(names[::2] if number % 2 else names[:2])
        other = set(names) - side
        sets = {"a": side, "b": other, "family": set(names[:2]), "not_family": set(names[2:]),
                "head": {names[0]}, "rest": set(names[1:]), "all": set(names), "none": set()}
        group = lambda key: "和".join(n for n in names if n in sets[key])
        for row, (text, key) in enumerate(prompts(group("a"), group("b"), family, names[0], group("rest"),
                                                   "开启" if number % 3 == 0 else "关掉", held=held)):
            first = rng.sample(names, len(names))
            for order in [first, first[::-1]]:
                state, question, options = affected_lamps_question(text, order, {n: n for n in order})
                gold = tuple(n for n in order if n in sets[key])
                # Counterbalance answer positions, including abstain at training time.
                keys = list(options)
                if not held:
                    rng.shuffle(keys)
                yield text, {"state": json.dumps(state, ensure_ascii=False), "questions": [
                    {"kind": "choice", "question": question, "options": [options[k] for k in keys],
                     "gold": keys.index(gold)}]}, {"room": number, "pattern": row, "names": order, "targets": list(gold)}


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    train = list(examples(TRAIN_ROOMS, random.Random(3913)))
    hold = list(examples(TEST_ROOMS, random.Random(3931), held=True))
    assert {t for t, _, _ in train}.isdisjoint(t for t, _, _ in hold)
    assert {n for _, _, c in train for n in c["names"]}.isdisjoint(n for _, _, c in hold for n in c["names"])
    random.Random(3959).shuffle(train)
    def write(name, rows):
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        (out / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()
    train_hash = write("train.jsonl", [v for _, v, _ in train])
    held_hash = write("held.jsonl", [{"text": t, **c} for t, _, c in hold])
    (out / "design.json").write_text(json.dumps(dict(train=train_hash, held=held_hash, steps=len(train)//4,
        examples=len(train), held_cases=len(hold), no_overlap=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
