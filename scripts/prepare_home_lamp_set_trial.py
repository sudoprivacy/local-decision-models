"""Freeze a balanced synthetic LoRA comparison for immediate lamp power decisions."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from check_home_lamp_set import fresh_cases
from check_lamp_partition_review import cases
from home_lamp_set import member_question, power_request_question, set_question


ROOMS = [
    ("琥珀灯", "帆形灯", "铜边灯"), ("扇形灯", "扶手灯", "方格灯"),
    ("雨纹灯", "廊檐灯", "门楣灯"), ("云纹灯", "书台灯", "展板灯"),
    ("折纸灯", "天幕灯", "脚边灯"), ("棱镜灯", "顶棚灯", "绒布灯"),
    ("青瓷灯", "挂画灯", "转角灯"), ("水晶灯", "花台灯", "岩壁灯"),
]


def requests(names, family, action):
    a, b, c, d = names
    verb = "打开" if action == "turn_on" else "关掉"
    opposite = "关掉" if action == "turn_on" else "打开"
    return [
        (f"{b}和{d}请维持原样，两盏{family}现在都{verb}。", [a, c]),
        (f"{verb}{b}跟{d}，{a}和{c}不要改变。", [b, d]),
        (f"保留{d}，所有没提到的灯请{verb}。", [a, b, c]),
        (f"请给{a}、{b}都{verb}。另外的维持。", [a, b]),
        (f"余下照旧，让{c}和{d}一起{verb}。", [c, d]),
        (f"把整个房间的照明都{verb}，不留例外。", names),
        (f"{family}一类都不必变更，请把其他灯{verb}。", [b, d]),
        (f"请{verb}{a}就够了。", [a]),
        (f"请{verb}{d}和{a}。", [a, d]),
        (f"把{b}、{c}两个同时{verb}吧。", [b, c]),
        (f"能说明一下只{verb}{b}跟{d}的方法吗？", []),
        (f"等下次我回来的时候，才把那些{family}{verb}。", []),
        (f"先不要{verb}{b}或{c}，等我回来。", []),
        (f"请{verb}{a}、{opposite}{b}，须同时处理。", []),
        (f"把{d}{verb}再关窗帘，两个动作都要完成。", []),
        (f"想知道{a}和{c}哪盏目前亮着。", []),
    ]


def example_row(spec, gold, rng):
    state, question, choices = spec
    keys = rng.sample(list(choices), len(choices))
    return {"state": json.dumps(state, ensure_ascii=False), "questions": [
        {"kind": "choice", "question": question, "options": [choices[k] for k in keys], "gold": keys.index(gold)}
    ]}


def build(root):
    rng = random.Random(12132026)
    held = {"original": cases(), "fresh": fresh_cases()}
    frozen_text = {text for suite in held.values() for text, _, _ in suite}
    held_names = {"灯带1", "筒灯", "灯带2", "射灯", "壁灯1", "阅读灯", "壁灯2", "吊灯"}
    pools = {k: [] for k in ("set", "direction", "member")}
    for family, left, right in ROOMS:
        names = [family + "1", left, family + "2", right]
        if held_names.intersection(names):
            raise ValueError("overlapping room names")
        for action in ("turn_on", "turn_off"):
            for text, targets in requests(names, family, action):
                if text in frozen_text:
                    raise ValueError("overlapping utterance")
                lights = {name: name for name in rng.sample(names, len(names))}
                pools["set"].append((bool(targets), example_row(set_question(text, lights), tuple(sorted(targets)), rng)))
                pools["direction"].append((bool(targets), example_row(power_request_question(text), action if targets else "none", rng)))
                for name in lights:
                    target = action if name in targets else "keep" if targets else "none"
                    pools["member"].append((bool(targets), example_row(member_question(text, lights, name), target, rng)))
    budgets = {"set": (80, 48), "direction": (60, 36), "member": (60, 36)}
    rows = []
    for name, (positive_count, negative_count) in budgets.items():
        for expected, count in ((True, positive_count), (False, negative_count)):
            choices = [row for positive, row in pools[name] if positive is expected]
            rows.extend(rng.sample(choices, count))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=False)
    encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    (data / "train.jsonl").write_bytes(encoded)
    for split in ("validation", "test"):
        (data / f"{split}.jsonl").write_bytes(b"")
    held_bytes = json.dumps(held, sort_keys=True, ensure_ascii=False).encode()
    (root / "held.private.json").write_bytes(held_bytes)
    (root / "design.json").write_text(json.dumps({
        "steps": len(rows) // 4, "no_overlap": True, "rows": len(rows), "allocation": budgets,
        "train": hashlib.sha256(encoded).hexdigest(), "held": hashlib.sha256(held_bytes).hexdigest(),
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
