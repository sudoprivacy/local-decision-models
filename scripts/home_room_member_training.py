"""Prepare synthetic contrastive lamp-scope decisions for the existing Swift scoring trainer."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from home_room_request_purpose import purpose_question
from home_room_selection import group_scope_question, lamp_member_question, single_lamp_question


# Names and layouts are invented. Each tuple names a repeated family and two other lamps.
LAYOUTS = (
    ("门楣灯", "墙角灯", "木台灯"), ("格子灯", "楼梯灯", "书案灯"),
    ("画廊灯", "壁龛灯", "石台灯"), ("橱架灯", "门柱灯", "门牌灯"),
    ("梁底灯", "水吧灯", "顶棚灯"), ("展柜灯", "长桌灯", "栏边灯"),
    ("中岛灯", "雨棚灯", "墙脚灯"), ("镜柜灯", "檐下灯", "方桌灯"),
)


def scenarios(family, featured, spare):
    names = [family + "1", family + "2", featured, spare]
    siblings = names[:2]
    others = siblings + [spare]
    return names, [
        (f"让{featured}原样待着，只把其余照明点亮。", "operate", "turn_on", others),
        (f"让{featured}原样待着，只把其余照明熄灭。", "operate", "turn_off", others),
        (f"让其余照明原样待着，只把{featured}点亮。", "operate", "turn_on", [featured]),
        (f"让其余照明原样待着，只把{featured}熄灭。", "operate", "turn_off", [featured]),
        (f"我留{family}那一对，不碰它们。余下的现在全开。", "operate", "turn_on", [featured, spare]),
        (f"我留{family}那一对，不碰它们。余下的现在全关。", "operate", "turn_off", [featured, spare]),
        (f"余下的留下，只需要把一对{family}都点起来。", "operate", "turn_on", siblings),
        (f"余下的留下，只需要把一对{family}都熄掉。", "operate", "turn_off", siblings),
        (f"除了{spare}，每一盏都给我开。", "operate", "turn_on", siblings + [featured]),
        (f"除了{spare}，每一盏都给我关。", "operate", "turn_off", siblings + [featured]),
        (f"别的照旧，这回单开{family}2。", "operate", "turn_on", [names[1]]),
        (f"别的照旧，这回单关{family}2。", "operate", "turn_off", [names[1]]),
        (f"把整间屋的照明全部打开。连{featured}也开。", "operate", "turn_on", names),
        (f"把整间屋的照明全部关闭。连{featured}也关。", "operate", "turn_off", names),
        (f"帮我记录“{spare}以外的灯都关了”这句话。", "text", None, []),
        (f"等散场以后再把{featured}之外的灯熄掉。", "rule", None, []),
        (f"先别动灯，包括{spare}和{family}。", "hold", None, []),
        (f"如果只点{featured}，在这里应该怎么操作？", "help", None, []),
        (f"看看{featured}以外的照明现在开着没有。", "read", None, []),
    ]


def prepare(root):
    rng = random.Random(121119)
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    cells = defaultdict(list)

    def record(stage, spec, gold):
        state, question, options = spec
        if (state.get("员工原话") or state.get("用户原话")) in held:
            raise ValueError("training utterance overlaps frozen evaluation")
        keys = list(options)
        rng.shuffle(keys)
        example = {"state": json.dumps(state, ensure_ascii=False), "questions": [
            {"kind": "choice", "question": question, "options": [options[k] for k in keys], "gold": keys.index(gold)}]}
        cells[stage, gold].append(example)

    for layout in LAYOUTS:
        names, cases = scenarios(*layout)
        for raw, purpose, action, selected in cases:
            order = names.copy()
            rng.shuffle(order)
            grouped = len(selected) > 1
            record("scope", group_scope_question(raw, True), grouped)
            record("purpose", purpose_question(raw), purpose)
            for name in names:
                member = action if name in selected else "preserve" if action else "unclear"
                record("member", lamp_member_question(raw, order, name), member)
                single = "group" if grouped else "single" if name in selected else "unclear"
                record("single", single_lamp_question(raw, order, name), single)

    rows = []
    for stage, per_label in (("member", 24), ("single", 24), ("scope", 24), ("purpose", 4)):
        for (kind, _), candidates in cells.items():
            if kind == stage:
                rows.extend(rng.sample(candidates, per_label))
    old = []
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        text = state.get("员工原话") or state.get("用户原话")
        if text and text not in held:
            old.append(row)
    rehearsal = 320 - len(rows)
    rows.extend(rng.sample(old, rehearsal))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    training = data / "train.jsonl"
    training.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
    for name in ("validation", "test"):
        (data / f"{name}.jsonl").write_bytes(b"")
    design = dict(steps=80, examples=len(rows), new_rows=len(rows) - rehearsal, rehearsal_rows=rehearsal,
                  held_texts=len(held), no_overlap=True, train=hashlib.sha256(training.read_bytes()).hexdigest())
    (root / "design.json").write_text(json.dumps(design), encoding="utf8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
