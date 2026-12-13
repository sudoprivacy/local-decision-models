"""Freeze synthetic single-light power supervision and a room/wording holdout."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random

from home_lamp_power_intent import question


TRAIN_ROOMS = [
    ("石榴灯", "青禾灯"), ("搁板灯", "书柜灯"), ("展架灯", "吊顶灯"),
    ("廊柱灯", "鞋柜灯"), ("水纹灯", "格栅灯"), ("试衣灯", "衣帽灯"),
    ("窗下灯", "窗台灯"), ("圆镜灯", "镜前灯"),
]
HOLDOUT_ROOMS = [("松针灯", "木纹灯"), ("展柜上灯", "展柜下灯"), ("门洞灯", "台阶灯")]
TRAIN = {
    "on": ["劳驾打开{a}", "只需要让{a}亮起来，其余保持原样", "留着{b}不动，把{a}开了",
           "可以开一下{a}吗", "我要{a}现在就亮着"],
    "off": ["关一下{a}吧", "让{a}灭掉，别动另外那盏", "保留{b}，只把{a}电源关了",
            "请只熄掉{a}", "能不能帮我把{a}关闭"],
    "other": ["同时打开{a}和{b}", "把{a}关闭再打开{b}", "只开{b}，{a}别动",
              "{a}的亮度调高一点", "让{a}的色温暖一些", "以后进门时才打开{a}",
              "教我如何关闭{a}", "{a}已经开着吗", "现在别把{a}关掉",
              "记下这句话：“打开{a}”，不用执行"],
}
HOLDOUT = {
    "on": ["点亮一下{a}，别的留原状", "其他照明先别碰，单开{a}",
           "麻烦给{a}通上电"],
    "off": ["我要单独把{a}熄了，旁边照旧", "让{a}休息吧，把电源切掉",
            "{b}保持，{a}不用亮了"],
    "other": ["{a}跟{b}都亮起来", "关{a}还要拉上窗帘", "留着{a}，只熄{b}",
              "我要给{a}换个偏冷的光色", "{a}能不能比现在更暗一些",
              "告诉我{a}怎么才能亮", "等十分钟再熄{a}", "先让我看看{a}亮没亮",
              "别执行我举的这个例子：请点亮{a}"],
}


def examples(rooms, forms, rng):
    for room_index, room in enumerate(rooms):
        for intent, patterns in forms.items():
            for pattern_index, pattern in enumerate(patterns):
                index = (room_index + pattern_index) % 2
                selected, other = room[index], room[1 - index]
                text = pattern.format(a=selected, b=other)
                for power in (False, True):
                    state, prompt, options = question(text, selected, power)
                    order = list(options)
                    rng.shuffle(order)
                    yield {
                        "state": json.dumps(state, ensure_ascii=False),
                        "questions": [{"kind": "choice", "question": prompt,
                                       "options": [options[k] for k in order], "gold": order.index(intent)}],
                    }, {"text": text, "lamp": selected, "power": power, "intent": intent}


def freeze(out):
    rng = random.Random(52013)
    pairs = list(examples(TRAIN_ROOMS, TRAIN, rng))
    rng.shuffle(pairs)
    holdout = [case for _, case in examples(HOLDOUT_ROOMS, HOLDOUT, rng)]
    assert {n for room in TRAIN_ROOMS for n in room}.isdisjoint(n for room in HOLDOUT_ROOMS for n in room)
    assert {c["text"] for _, c in pairs}.isdisjoint(c["text"] for c in holdout)
    assert {f for forms in TRAIN.values() for f in forms}.isdisjoint(f for forms in HOLDOUT.values() for f in forms)
    counts = Counter((c["intent"], c["power"]) for _, c in pairs)
    assert all(counts[i, False] == counts[i, True] > 0 for i in TRAIN)
    raw = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row, _ in pairs)
    blind = json.dumps(holdout, ensure_ascii=False).encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / "train.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    (out / "held.private.json").write_bytes(blind)
    design = {"train": hashlib.sha256(raw).hexdigest(), "held": hashlib.sha256(blind).hexdigest(),
              "examples": len(pairs), "steps": 80, "held_cases": len(holdout), "no_overlap": True}
    (out / "design.json").write_text(json.dumps(design), encoding="utf-8")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    print(freeze(parser.parse_args().out))
