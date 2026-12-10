"""Prepare a synthetic LoRA contrast for the per-lamp question used by the room scorer."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from home_room_selection import lamp_member_question


TRAIN_ROOMS = [
    ("横梁灯", "格架灯", "地角灯"), ("檀木灯", "水纹灯", "纸伞灯"),
    ("月台灯", "转门灯", "木桥灯"), ("展柜灯", "浮雕灯", "竹帘灯"),
]
TEST_ROOMS = [("碧瓦灯", "黄铜灯", "棋桌灯"), ("釉面灯", "圆窗灯", "竹榻灯")]

# Each verb is tried in both directions. The slot names refer to synthetic fixtures.
TRAIN = [
    ("all", "这屋里所有的灯都{verb}，一个都不用留。"),
    ("only", "只{verb}{a}，别的几盏保持。"),
    ("except", "只留{a}原样，别的几盏都{verb}。"),
    ("family", "两盏{f}一并{verb}，剩余的不用动。"),
    ("except_family", "两盏{f}不用动，把其余的都{verb}。"),
    ("only", "其他照旧，本次单独把{a}{verb}。"),
    ("except", "其余照明都{verb}，唯独{a}不要碰。"),
    ("passive", "如果想把{a}以外的灯{verb}，应该怎么操作？只问方法。"),
]
TEST = [
    ("all", "能把这一屋的照明全都{verb}吗？我现在就要。"),
    ("only", "麻烦就{a}一盏{verb}，其他继续照原先那样。"),
    ("except", "麻烦就{a}一盏维持，其余该{verb}的都{verb}。"),
    ("family", "把两只{f}都{verb}吧，范围就这俩。"),
    ("except_family", "两只{f}照旧，剩余每一盏现在都{verb}。"),
    ("only", "我只想让{a}{verb}，余下照旧就好。"),
    ("except", "除了{a}，这间的灯都给我{verb}。"),
    ("passive", "我在编使用说明，解释一下如何把柜子旁的灯{verb}。"),
    ("passive", "现在先保持原状，晚一些再把{a}{verb}。"),
]


def scenarios(rooms, templates, rng):
    for room_index, (family, single, other) in enumerate(rooms):
        names = [family + "1", family + "2", single, other]
        for i, (scope, template) in enumerate(templates):
            # Matched "only this one" / "all except this one" turns refer to the same lamp.
            named = names[(room_index + (2 if i >= 5 else 0)) % len(names)]
            for verb, action in (("打开", "turn_on"), ("关掉", "turn_off")):
                affected = {"all": names, "only": [named], "except": [n for n in names if n != named],
                            "family": names[:2], "except_family": names[2:], "passive": []}[scope]
                order = rng.sample(names, len(names))
                yield {"text": template.format(f=family, a=named, verb=verb), "names": order, "scope": scope,
                       "expected": {n: action if n in affected else "unclear" if scope == "passive" else "preserve"
                                    for n in names}}


def prepare(root):
    rng = random.Random(121125)
    train = list(scenarios(TRAIN_ROOMS, TRAIN, rng))
    held = list(scenarios(TEST_ROOMS, TEST, rng))
    held_text = {s["text"] for s in held}
    assert held_text.isdisjoint(s["text"] for s in train)
    assert not ({n for s in held for n in s["names"]} & {n for s in train for n in s["names"]})
    examples = []
    for s in train:
        for name in s["names"]:
            state, prompt, choices = lamp_member_question(s["text"], s["names"], name)
            order = rng.sample(list(choices), len(choices))
            examples.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                {"kind": "choice", "question": prompt, "options": [choices[k] for k in order],
                 "gold": order.index(s["expected"][name])}]})
    parent = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    for row in parent:
        state = json.loads(row["state"])
        if (state.get("员工原话") or state.get("用户原话")) in held_text:
            raise ValueError("Held utterance already present in the parent training file")
    assert len(examples) == 256
    examples.extend(rng.sample(parent, 64))
    rng.shuffle(examples)
    data = root / "data"
    data.mkdir()
    wire = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples).encode()
    (data / "train.jsonl").write_bytes(wire)
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    held_bytes = json.dumps(held, ensure_ascii=False, sort_keys=True).encode()
    (root / "held.private.json").write_bytes(held_bytes)
    (root / "design.json").write_text(json.dumps({
        "steps": 80, "no_overlap": True, "examples": len(examples), "rehearsal_rows": 64,
        "train": hashlib.sha256(wire).hexdigest(), "held": hashlib.sha256(held_bytes).hexdigest(),
        "held_scenarios": len(held), "evaluation_orders": ["forward", "reverse"],
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    prepare(parser.parse_args().root)
