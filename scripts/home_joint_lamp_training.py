"""Prepare matched employee requests for a single lamp group/direction decision."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from check_home_lamp_set_training import cases
from home_room_lamp_sets import joint_question, lamp_scopes

PAIRS = {"excluded-direction": 32, "exclusive-scope": 28, "all-direction": 16, "family-direction": 12,
         "explain-or-act": 16, "wait-or-act": 10, "other-hardware": 12, "read-or-hold": 2}


def prepare(root):
    rng = random.Random(121121)
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    for frozen in ("r20-evaluation.json", "fresh-evaluation.json"):
        held.update(raw for _, _, raw, *_ in cases(root, frozen))
    bank = defaultdict(list)
    seen = set()
    for pair in json.loads((root / "r21-contrasts.json").read_bytes()):
        signature = tuple(sorted(pair["names"])), pair["contacts"], tuple(raw for raw, _ in pair["turns"])
        if signature in seen:
            continue
        seen.add(signature)
        names = list(pair["names"])
        rng.shuffle(names)
        scopes = lamp_scopes(names)
        rows = []
        order = None
        for raw, answer in pair["turns"]:
            if raw in held:
                raise ValueError("Training utterance in evaluation")
            state, prompt, options = joint_question(raw, names, scopes, pair["contacts"])
            key = tuple(answer) if isinstance(answer, list) else answer
            if order is None:
                order = list(options)
                rng.shuffle(order)
            rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                {"kind": "choice", "question": prompt, "options": [options[k] for k in order], "gold": order.index(key)}]})
        if len(rows) != 2 or rows[0]["questions"][0]["gold"] == rows[1]["questions"][0]["gold"]:
            raise ValueError("Each contrast needs two different decisions")
        bank[pair["kind"]].append(rows)

    rows = []
    for kind, n in PAIRS.items():
        for pair in rng.sample(bank[kind], n):
            rows.extend(pair)
    new_rows = len(rows)
    rehearsal = []
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        context = json.loads(row["state"])
        if (context.get("用户原话") or context.get("员工原话")) not in held:
            rehearsal.append(row)
    rows.extend(rng.sample(rehearsal, 320 - new_rows))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    contents = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    (data / "train.jsonl").write_bytes(contents)
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    design = dict(steps=80, examples=len(rows), new_rows=new_rows, rehearsal_rows=len(rows) - new_rows,
                  held_texts=len(held), no_overlap=True, train=hashlib.sha256(contents).hexdigest())
    (root / "design.json").write_text(json.dumps(design), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    prepare(parser.parse_args().root)
