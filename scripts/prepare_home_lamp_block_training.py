"""Prepare synthetic examples for scoring immediate group intent and membership in one batch."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from home_lamp_block_plan import lamp_block_questions


def commands(names, family_size):
    family = names[0].rstrip("1")
    first, last = names[0], names[-1]
    family_ids = set(range(family_size))
    all_ids = set(range(len(names)))
    others = all_ids - family_ids
    return [
        (f"现在把房内这{len(names)}个灯都给点起来。", "turn_on", all_ids),
        ("光线不用留了，把照明全熄掉。", "turn_off", all_ids),
        (f"把{family}也算上，我要屋里每盏都开着。", "turn_on", all_ids),
        (f"熄灯吧，包括{last}，一盏也不剩。", "turn_off", all_ids),
        (f"只让这一排{family}亮着，别处原样。", "turn_on", family_ids),
        (f"要灭的是{family}那排，其余都不用动。", "turn_off", family_ids),
        (f"保留{family}别碰，其余都给点上。", "turn_on", others),
        (f"除了{family}那一排全关掉。", "turn_off", others),
        (f"开{last}和{first}，只要这两个。", "turn_on", {0, len(names) - 1}),
        (f"麻烦关{first}还有{last}。", "turn_off", {0, len(names) - 1}),
        (f"我要{first}保持这样，其余全部开启。", "turn_on", all_ids - {0}),
        (f"{last}别动，其他照明请全部关闭。", "turn_off", all_ids - {len(names) - 1}),
        (f"把{first}和{last}同时调亮一点。", "other", set()),
        (f"用英文怎么说‘请把{family}点亮’？", "other", set()),
        (f"我明晚到家再把{family}全开。", "other", set()),
        (f"不用帮我灭{family}，先别动。", "other", set()),
        (f"请教一下{family}一起开是怎么配的。", "other", set()),
        (f"仅仅开一盏{first}就行。", "other", set()),
        (f"关掉{last}，其他的留着。", "other", set()),
        (f"让{first}点亮，{last}熄灭。", "other", set()),
        (f"把窗帘收到顶，同时照亮{family}。", "other", set()),
        ("把继电器的两组输出一起接通。", "other", set()),
        (f"查查{first}是不是还亮着。", "other", set()),
        (f"撤回刚才关掉{family}那步。", "other", set()),
    ]


def prepare(root):
    rng = random.Random(121310)
    held = json.loads((root / "held.private.json").read_bytes())
    frozen = {row[0] for cases in held.values() for row in cases}
    pools = defaultdict(list)
    rooms = (
        ("檐口灯", "门斗灯", "阅览灯", "端景灯"),
        ("平台灯", "卡座灯", "展柜灯", "镜柜灯"),
        ("吊环灯", "梯级灯", "画台灯", "地脚灯"),
        ("沿墙灯", "吊臂灯", "起夜灯", "台阶灯"),
        ("窗沿灯", "庭院灯", "过道灯", "寝台灯"),
        ("酒架灯", "配餐灯", "镜台灯", "玄关灯"),
        ("池畔灯", "灯箱", "阅读灯", "小桌灯"),
        ("地槽灯", "工作灯", "步道灯", "门廊灯"),
    )
    for index, (family, *others) in enumerate(rooms):
        family_size = 2 + index % 3
        names = [family + str(i + 1) for i in range(family_size)] + others[:2 + index % 2]
        devices = [{"label": f"L{i}", "display_name": name, "product_type": 3} for i, name in enumerate(names)]
        devices += [{"label": "电机", "display_name": "窗帘", "product_type": 6},
                    {"label": "控制器", "display_name": "双路继电器", "product_type": 7}]
        for raw, action, ids in commands(names, family_size):
            if raw in frozen:
                raise ValueError("Training command overlaps a frozen command")
            selected = {f"L{i}" for i in ids}
            for _ in range(2):
                rng.shuffle(devices)
                specs = lamp_block_questions(raw, {"devices": devices})
                for stage, (state, question, options) in enumerate(specs):
                    gold = action
                    category = action
                    if stage >= 2:
                        stage = 2
                        gold = "unknown" if action == "other" else max(
                            (key for key in options if isinstance(key, tuple) and selected.issuperset(key)),
                            key=len,
                        )
                        category = "unknown" if gold == "unknown" else "empty" if not gold else "selected"
                    keys = list(options)
                    rng.shuffle(keys)
                    choice = {"kind": "choice", "question": question, "options": [options[k] for k in keys],
                              "gold": keys.index(gold)}
                    pools[stage, category].append({"state": json.dumps(state, ensure_ascii=False), "questions": [choice]})
    rows = []
    sizes = {(0, "turn_on"): 28, (0, "turn_off"): 28, (0, "other"): 36,
             (1, "turn_on"): 24, (1, "turn_off"): 24, (1, "other"): 24,
             (2, "unknown"): 36, (2, "empty"): 32, (2, "selected"): 88}
    for category, count in sizes.items():
        unique = {json.dumps(row, ensure_ascii=False): row for row in pools[category]}
        rows.extend(rng.sample(list(unique.values()), count))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir()
    path = data / "train.jsonl"
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
    for split in ("validation", "test"):
        (data / f"{split}.jsonl").write_bytes(b"")
    design = {"examples": len(rows), "steps": 80, "synthetic_rooms": len(rooms), "held_utterances": len(frozen),
              "train": hashlib.sha256(path.read_bytes()).hexdigest(), "no_overlap": True,
              "held": hashlib.sha256((root / "held.private.json").read_bytes()).hexdigest()}
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(prepare(parser.parse_args().directory)))
