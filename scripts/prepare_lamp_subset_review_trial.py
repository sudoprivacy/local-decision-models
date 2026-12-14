"""Freeze synthetic training rows and independent plan checks before fitting a lamp-scope reviewer."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from compare_lamp_subset_review import proposals, review_question
from compare_lamp_subset_scoring import cases
from home_lamp_subset_review_training import generate


def frozen_plan_checks(original):
    hold = []
    for fixture in ("archived", "renamed", "new_wording"):
        room = deepcopy(original)
        lamps = [x for x in room["devices"] if x["product_type"] == 3]
        if fixture != "archived":
            names = (
                ("灯槽1", "内嵌灯", "灯槽2", "过道灯")
                if fixture == "renamed"
                else ("画廊线灯1", "接待吊灯", "画廊线灯2", "柜顶灯")
            )
            for row, name in zip(lamps, names, strict=True):
                row["display_name"] = name
        suite = cases(room)
        if fixture == "new_wording":
            ids = [x["label"] for x in lamps]
            suite = [
                (str(i), text, {ids[k] for k in target}, "turn_on" if target else "passive")
                for i, (text, target) in enumerate(
                    [
                        ("请让两根画廊线灯亮起来，前台和柜子上面的灯不要调整。", [0, 2]),
                        ("要亮的只有接待吊灯与柜顶灯。", [1, 3]),
                        ("除了画廊线灯2以外，别的都给我点亮。", [0, 1, 3]),
                        ("柜顶灯不必开，余下三盏全都开启。", [0, 1, 2]),
                        ("画廊线灯1跟柜顶灯现在要用，请打开。", [0, 3]),
                        ("现在仅让接待吊灯、画廊线灯2亮着，别碰另外两盏。", [1, 2]),
                        ("保留两条画廊线灯，剩下的都点亮吧。", [1, 3]),
                        ("不用动柜顶灯跟接待吊灯，画廊的两条线灯点亮。", [0, 2]),
                        ("我在做说明书，请写一句让画廊线灯打开的指令。", []),
                        ("这些灯哪些已经打开？想看看现在状态。", []),
                        ("这不是开灯指令，我只是想知道这两盏灯怎么分。", []),
                        ("等下有人来再开柜顶灯和接待吊灯，现在别动。", []),
                    ]
                )
            ]
        for tag, text, want, goal in suite:
            if goal != "passive" and len(want) not in (2, 3):
                continue
            for plan in proposals(room, want, goal):
                state, q, options = review_question(text, plan, "original")
                hold.append(
                    dict(
                        fixture=fixture, case=tag, state=state, question=q, options=options, gold=plan["want"]
                    )
                )
    return hold


def prepare(room, output):
    held = frozen_plan_checks(room)
    held_texts = {x["state"]["员工原话"] for x in held}
    train = generate(held_texts)
    train_texts = {json.loads(row["state"])["员工原话"] for row in train}
    if train_texts & held_texts or len(held) != 780 or len(train) != 320:
        raise ValueError("Unexpected dataset size or train/holdout overlap")
    output.mkdir(exist_ok=False)
    data = output / "data"
    data.mkdir()
    training_file = data / "train.jsonl"
    training_file.write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in train).encode())
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    held_file = output / "held.private.json"
    held_file.write_bytes(json.dumps(held, ensure_ascii=False).encode())

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    design = {
        "train": digest(training_file),
        "held": digest(held_file),
        "no_overlap": True,
        "steps": 80,
        "examples": len(train),
        "held_rows": len(held),
        "train_utterances": len(train_texts),
        "held_utterances": len(held_texts),
    }
    (output / "design.json").write_text(json.dumps(design), encoding="utf8")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived_room", type=Path, help="Private archive containing env.room")
    parser.add_argument("output", type=Path, help="New private bundle directory")
    args = parser.parse_args()
    print(json.dumps(prepare(json.loads(args.archived_room.read_bytes())["env"]["room"], args.output)))
