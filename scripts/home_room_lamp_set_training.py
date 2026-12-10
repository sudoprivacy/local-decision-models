"""Prepare a bounded, synthetic lamp-set LoRA comparison using the existing Swift decision schema."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from check_home_lamp_set_training import cases as held_out
from home_room_lamp_sets import action_question, lamp_scopes, scope_question


def prepare(root):
    rng = random.Random(210611)
    held = {raw for _, _, raw, *_ in held_out(root)}
    held.update(json.loads((root/"held-texts.json").read_bytes()))
    cells = defaultdict(list)

    def put(kind, label, spec):
        state, question, options = spec
        if state["员工原话"] in held:
            raise ValueError("overlapping evaluation utterance")
        keys = list(options)
        rng.shuffle(keys)
        row = {"state": json.dumps(state, ensure_ascii=False), "questions": [
            {"kind":"choice", "question":question, "options":[options[k] for k in keys], "gold":keys.index(label)}]}
        cells[kind].append(row)

    layouts = json.loads((root / "r20-synthetic-train.json").read_bytes())
    for layout in layouts:
        for raw, action, correct_scope in layout["examples"]:
            names = list(layout["names"])
            rng.shuffle(names)
            scopes = lamp_scopes(names)
            put("scope-active" if correct_scope!="clarify" else "scope-passive", correct_scope,
                scope_question(raw, names, scopes))
            if correct_scope != "clarify":
                proposed = correct_scope
                alternatives = [k for k in scopes if k != correct_scope]
                wrong = "全部灯具" if correct_scope != "全部灯具" else rng.choice(alternatives)
                affected = list(scopes[wrong])
                put("different", "different", action_question(raw, affected, [n for n in names if n not in affected]))
            else:
                proposed = rng.choice(list(scopes))
            affected = list(scopes[proposed])
            put(action, action, action_question(raw, affected, [n for n in names if n not in affected]))

    budget = {"turn_on":32, "turn_off":32, "different":40, "help":27, "hold":29,
              "scope-active":64, "scope-passive":32}
    rows = []
    for key, count in budget.items():
        # Balance independently by label, without oversampling an identical input.
        unique = {json.dumps(row, ensure_ascii=False):row for row in cells[key]}
        rows.extend(rng.sample(list(unique.values()), count))
    old = []
    for line in (root/"parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        if (state.get("员工原话") or state.get("用户原话")) not in held:
            old.append(row)
    rehearsal = 320-len(rows)
    rows.extend(rng.sample(old,rehearsal))
    rng.shuffle(rows)
    data = root/"data"
    data.mkdir(exist_ok=True)
    training = data/"train.jsonl"
    training.write_bytes("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows).encode())
    for name in ("validation","test"):
        (data/(name+".jsonl")).write_bytes(b"")
    result = dict(steps=80, examples=len(rows), new_rows=sum(budget.values()), rehearsal_rows=rehearsal,
                  held_texts=len(held), no_overlap=True, train=hashlib.sha256(training.read_bytes()).hexdigest())
    (root/"design.json").write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_directory", type=Path, help="Private job directory containing frozen synthetic inputs")
    prepare(parser.parse_args().job_directory)
