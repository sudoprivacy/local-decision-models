"""Prepare synthetic supervision for the independent registered-lamp scope vote."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from home_room_group_review import catalog_question


def prepare(root):
    rng = random.Random(121306)
    held = json.loads((root / "held.private.json").read_text(encoding="utf-8"))
    held_text = {case[0] for cases in held.values() for case in cases}
    families = [
        ("画框灯", "轨道灯", "工作灯"),
        ("柜沿灯", "小夜灯", "洗墙灯"),
        ("书架灯", "廊顶灯", "长桌灯"),
        ("镜前灯", "餐边灯", "门廊灯"),
        ("栏杆灯", "茶几灯", "床头灯"),
        ("展台灯", "门斗灯", "灯箱"),
        ("树池灯", "立柱灯", "庭院灯"),
        ("顶槽灯", "落脚灯", "柜底灯"),
    ]
    examples = []
    for family, single, other in families:
        names = [family + "1", family + "2", single, other]
        devices = [{"label": f"L{i}", "product_type": 3, "display_name": name} for i, name in enumerate(names)]
        both, rest = (0, 1), (2, 3)
        cases = [
            ("这一屋的照明全请你熄灭。", (0, 1, 2, 3)),
            ("四个灯一个也别漏，通通点上。", (0, 1, 2, 3)),
            (f"连{family}带{single}和{other}都亮起来。", (0, 1, 2, 3)),
            (f"这回改整个房间，{family}也包括在内，关灯吧。", (0, 1, 2, 3)),
            (f"把这对{family}一起点亮，其余照旧。", both),
            (f"{single}和{other}给我留着，只灭{family}。", both),
            (f"只给{family}这两盏送电。", both),
            (f"就把{names[1]}、{names[0]}熄了。", both),
            (f"{family}一盏都别关，余下的都熄灭。", rest),
            (f"屋里除了{family}以外，照明全部点上。", rest),
            (f"{other}跟{single}一起开，别碰那对{family}。", rest),
            (f"这回留住{family}，把另外两盏熄掉。", rest),
            (f"开{names[0]}跟{other}，其余的先搁着。", (0, 3)),
            (f"保持{names[1]}与{other}，其余都打开。", (0, 2)),
            (f"我只要{names[1]}和{single}亮起来。", (1, 2)),
            (f"就让{names[0]}维持原样，把别的都开启。", (1, 2, 3)),
            (f"保留{single}的电源状态，另外三盏请熄灭。", (0, 1, 3)),
            (f"请讲讲怎么一起关闭{family}，暂时不用动。", ()),
            (f"明晚我回来时，再开除{family}外的灯。", ()),
            (f"帮我看看{single}和{other}现在是否开着。", ()),
            (f"先别点亮任何一盏{family}。", ()),
            (f"只想听下全屋熄灯如何设置。房间有{other}。", ()),
        ]
        for raw, indices in cases:
            if raw in held_text:
                raise ValueError("A frozen utterance also appears in the training set")
            truth = tuple(f"L{i}" for i in sorted(indices))
            possibilities = [("L0", "L1"), ("L2", "L3"), ("L0", "L2"), ("L1", "L3"), ("L0", "L2", "L3")]
            rng.shuffle(possibilities)
            for proposed in [
                truth if len(truth) >= 2 else possibilities[-1],
                possibilities[0],
                possibilities[1],
            ]:
                rng.shuffle(devices)
                state, question, options = catalog_question(raw, {"devices": devices}, proposed)
                keys = list(options)
                rng.shuffle(keys)
                gold = truth if truth in options else "other"
                choice = {
                    "kind": "choice",
                    "question": question,
                    "options": [options[key] for key in keys],
                    "gold": keys.index(gold),
                }
                row = {"state": json.dumps(state, ensure_ascii=False), "questions": [choice]}
                examples.append((not indices, row))
    rows = rng.sample([row for neg, row in examples if neg], 80) + rng.sample(
        [row for neg, row in examples if not neg], 240
    )
    rng.shuffle(rows)
    assert len({json.dumps(row, ensure_ascii=False) for row in rows}) == len(rows)
    data = root / "data"
    data.mkdir()
    path = data / "train.jsonl"
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
    for name in ("test.jsonl", "validation.jsonl"):
        (data / name).write_bytes(b"")
    design = {
        "steps": 80,
        "train": hashlib.sha256(path.read_bytes()).hexdigest(),
        "held": hashlib.sha256((root / "held.private.json").read_bytes()).hexdigest(),
        "examples": len(rows),
        "no_overlap": True,
        "held_utterances": len(held_text),
        "synthetic_rooms": len(families),
    }
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(prepare(parser.parse_args().directory)))
