"""Build the isolated scope-only LoRA contrast from synthetic rooms and frozen evaluation cases."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from home_room_selection import membership_question
from prepare_home_lamp_member_trial import scenarios


ROOMS = [
    ("兰亭灯", "玉盘灯", "玄石灯"), ("合页灯", "浅池灯", "细竹灯"),
    ("雕花灯", "橡木灯", "镜柜灯"), ("石台灯", "鸢尾灯", "木格灯"),
]
TEMPLATES = [
    ("only", "请把{a}{verb}，只动这一盏。"),
    ("except", "请把除{a}以外所有照明{verb}，它照旧。"),
    ("family", "标成{f}的一号跟二号都要{verb}，其他维持。"),
    ("except_family", "别碰标成{f}的那一对；房里其他灯请{verb}。"),
    ("only", "{verb}的对象就{a}，其余还是原来的样子。"),
    ("except", "{a}不在名单内。名单是本屋所有其他灯，现在都{verb}。"),
    ("family", "这间只需要把成对的{f}{verb}。"),
    ("except_family", "这间除了成对的{f}，需要把其余照明都{verb}。"),
    ("all", "整个房间都要一起{verb}，包含角落所有照明。"),
    ("passive", "给我写一个日后{verb}{a}的教程，今天不要执行。"),
    ("passive", "我想问这两盏{f}能否一起{verb}，暂时不要试。"),
    ("only", "请单独{verb}{a}，就这样。"),
    ("except", "让{a}停在目前的状态，剩下的灯都给我{verb}。"),
    ("family", "把名字同属{f}的灯{verb}，其它保留现状就好。"),
    ("except_family", "本次{verb}的包括屋里的灯，但是跳过所有{f}。"),
    ("all", "把每一盏照明都{verb}，全部都算。"),
]
ROLE = {"turn_on": "included", "turn_off": "included", "preserve": "unchanged", "unclear": "no_instruction"}


def prepare(root, probe, parent):
    rng = random.Random(121126)
    held_wire = probe.read_bytes()
    suites = json.loads(held_wire)
    held = [case for cases in suites.values() for case in cases]
    held_text = {case["text"] for case in held}
    held_names = {name for case in held for name in case["names"]}
    rows = []
    for case in scenarios(ROOMS, TEMPLATES, rng):
        if case["text"] in held_text or not held_names.isdisjoint(case["names"]):
            raise ValueError("Training data overlaps with the held cases")
        for name in case["names"]:
            state, question, choices = membership_question(case["text"], case["names"], name)
            order = rng.sample(list(choices), len(choices))
            rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [{
                "kind": "choice", "question": question, "options": [choices[k] for k in order],
                "gold": order.index(ROLE[case["expected"][name]]),
            }]})
    member_rows = len(rows)
    rehearsal = [json.loads(line) for line in parent.read_bytes().splitlines()]
    for row in rehearsal:
        state = json.loads(row["state"])
        if (state.get("员工原话") or state.get("用户原话")) in held_text:
            raise ValueError("The parent data contains held text")
    rows.extend(rng.sample(rehearsal, 64))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir()
    train = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    (data / "train.jsonl").write_bytes(train)
    for split in ["validation", "test"]:
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "held.private.json").write_bytes(held_wire)
    (root / "design.json").write_text(json.dumps({
        "train": hashlib.sha256(train).hexdigest(), "held": hashlib.sha256(held_wire).hexdigest(),
        "steps": len(rows) // 4, "examples": len(rows), "scope_rows": member_rows,
        "held_sizes": {k: len(v) for k, v in suites.items()}, "no_overlap": True,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.probe, args.parent)
