"""Train the inventory member vote on complementary instructions about the same lamps."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from compare_lamp_subset_scoring import cases
from home_lamp_subset_review_training import TRAIN_NAMES
from home_room_selection import membership_question
from prepare_lamp_subset_review_trial import frozen_plan_checks


def generate(seed=851214):
    rng = random.Random(seed)
    rows = []
    used = set()
    for group in range(20):
        for _ in range(200):
            family, left, right = rng.sample(TRAIN_NAMES, 3)
            names = [family + "1", left, family + "2", right]
            all_ids = set(range(4))
            pair = {0, 2} if group % 2 == 0 else set(rng.sample(range(4), 2))
            subject = family + "这一组" if group % 2 == 0 else "和".join(names[i] for i in sorted(pair))
            verb = rng.choice(("开启", "点亮", "熄灭", "关掉"))
            direct = f"现在把{subject}{verb}，剩下的都不用调整。"
            inverse = f"现在把其余的灯{verb}，{subject}不用调整。"
            if group % 2:
                direct = f"其他灯不用调整，请{verb}{subject}。"
                inverse = f"{subject}保留原样，请{verb}其余的灯。"
            global_text = f"麻烦把房间里的灯全都{verb}，包括{subject}。"
            single = rng.choice(sorted(pair))
            single_text = f"只需{verb}{names[single]}，还有几盏不动。"
            passive = rng.choice(("明天再做这个，现在不动：", "解释这句话就行：", "帮我写下这项安排：")) + direct
            examples = [
                (direct, pair), (inverse, all_ids - pair),
                (global_text, all_ids) if group % 2 == 0 else (single_text, {single}),
                (passive, None),
            ]
            if used.isdisjoint(text for text, _ in examples):
                break
        else:
            raise ValueError("Repeated synthetic training requests")
        used.update(text for text, _ in examples)
        names_order = list(range(4))
        rng.shuffle(names_order)
        display = [names[i] for i in names_order]
        for text, active in examples:
            for i, name in enumerate(names):
                state, question, options = membership_question(text, display, name)
                gold = "no_instruction" if active is None else "included" if i in active else "unchanged"
                choices = list(options.values())
                rng.shuffle(choices)
                rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                    {"kind": "choice", "question": question, "options": choices, "gold": choices.index(options[gold])}
                ]})
    rng.shuffle(rows)
    return rows


def held_cases(archive):
    from copy import deepcopy

    rooms = {}
    for tag, aliases in (("archived", None), ("renamed", ("灯槽1", "内嵌灯", "灯槽2", "过道灯")),
                         ("new_wording", ("画廊线灯1", "接待吊灯", "画廊线灯2", "柜顶灯"))):
        room = deepcopy(archive)
        lamps = [d for d in room["devices"] if d["product_type"] == 3]
        if aliases is not None:
            for lamp, name in zip(lamps, aliases, strict=True):
                lamp["display_name"] = name
        rooms[tag] = (room, lamps)
    new = {}
    for check in frozen_plan_checks(archive):
        if check["fixture"] == "new_wording":
            text = check["state"]["员工原话"]
            wanted = new.setdefault(text, set())
            if check["gold"]:
                wanted.update(check["state"]["将被操作的全部设备"])
    held = []
    for tag, (room, lamps) in rooms.items():
        suite = cases(room) if tag != "new_wording" else [
            (str(index), text, {d["label"] for d in lamps if d["display_name"] in wanted},
             "turn_on" if wanted else "passive") for index, (text, wanted) in enumerate(new.items())
        ]
        for case, text, wanted, goal in suite:
            held.append({"fixture": tag, "case": case, "text": text, "goal": goal, "wanted": sorted(wanted),
                         "labels": [d["label"] for d in lamps], "names": [d["display_name"] for d in lamps]})
    return held


def reserved_cases(archive):
    """A separate, never-trained catalog with two numbered families and paired scope inversions."""
    names = ["展架灯1", "门廊灯1", "展架灯2", "门廊灯2"]
    labels = [d["label"] for d in archive["devices"] if d["product_type"] == 3]
    if len(labels) != 4 or len(set(labels)) != 4:
        raise ValueError("Expected four distinct fixtures")
    requests = [
        ("展架那两盏请都开着，门廊照旧。", "turn_on", (0, 2)),
        ("展架那两盏请都照旧，门廊开着。", "turn_on", (1, 3)),
        ("不用关门廊那组，把展架的两盏关了。", "turn_off", (0, 2)),
        ("不用关展架那组，把门廊的两盏关了。", "turn_off", (1, 3)),
        ("留着门廊灯2和展架灯1，另外两盏熄掉。", "turn_off", (1, 2)),
        ("熄掉门廊灯2和展架灯1，另外两盏留着。", "turn_off", (0, 3)),
        ("两组的1号都点亮。两组的2号都保持。", "turn_on", (0, 1)),
        ("两组的1号都保持。两组的2号都点亮。", "turn_on", (2, 3)),
        ("除了展架灯2不要碰，另外三盏都亮起来。", "turn_on", (0, 1, 3)),
        ("除了门廊灯2不要碰，另外三盏都亮起来。", "turn_on", (0, 1, 2)),
        ("把展架和门廊的四盏统统关掉。", "turn_off", (0, 1, 2, 3)),
        ("门廊灯2这一盏关掉即可。", "turn_off", (3,)),
        ("如何描述‘让两组的1号亮起来’才不会歧义？", "passive", ()),
        ("两组的2号刚刚是亮的吗？", "passive", ()),
        ("展架的两盏等闭店的时候再关，现在先留着。", "passive", ()),
        ("我还没挑好，就先别管门廊那两盏。", "passive", ()),
    ]
    return [{"fixture": "two_families", "case": str(i), "names": names, "labels": labels,
             "text": text, "goal": goal, "wanted": [labels[j] for j in indices]}
            for i, (text, goal, indices) in enumerate(requests)]


def freeze(archive, dest):
    rows = generate()
    held = held_cases(archive)
    train_texts = {json.loads(row["state"])["员工原话"] for row in rows}
    if len(rows) != 320 or len(held) != 88 or train_texts.intersection(x["text"] for x in held):
        raise ValueError("Incomplete design or overlap")
    data = dest / "data"
    data.mkdir()
    train = data / "train.jsonl"
    train.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    held_file = dest / "held.private.json"
    held_file.write_bytes(json.dumps(held, ensure_ascii=False).encode())
    plan = {"examples": len(rows), "held_cases": len(held), "steps": 80, "no_overlap": True,
            "train": hashlib.sha256(train.read_bytes()).hexdigest(),
            "held": hashlib.sha256(held_file.read_bytes()).hexdigest(),
            "acceptance": "Compare full room exact target+direction, regressions, and overreach per fixture. "
                          "Do not promote on member-only gains."}
    (dest / "design.json").write_text(json.dumps(plan), encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("job_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(json.loads(args.archive.read_bytes())["env"]["room"], args.job_dir)))
