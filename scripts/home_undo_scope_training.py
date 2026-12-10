"""Generate synthetic contrasts for undoing a named lamp versus the whole room's latest change."""

import hashlib
import json
import random
from pathlib import Path

from home_power_reference import named_reference_question, reference_kind_question
from home_undo_contrast_training import TRAIN_NAMES


# The pair shares its vocabulary; only the intended reference or requested outcome changes.
FAMILIES = (
    ("把{a}自己的最后一笔灯控退回", "把全屋最后一笔灯控退回，哪盏都行"),
    ("请恢复{a}那里的最近一回操作", "请恢复现场最近一回操作，灯名按记录定"),
    ("替我取消{a}最近的那笔电源操作", "替我取消时间排在最后的那笔电源操作"),
    ("上一次弄了好几盏，这次只把{a}的最后一个变动反过来",
     "上一次弄了好几盏，这次只把房间最后一个变动反过来"),
)
FORMS = (
    ("{op}，马上照办。", "我要记录处理方法，怎样才能{op}？", "先留着，周五下班再{op}。"),
    ("麻烦现在就{op}，可以吗？", "系统是否允许我{op}？先说明就好。", "原本打算{op}，现在保留。"),
    ("我已决定，请{op}。", "别人问我怎么{op}，给我讲一遍流程。", "别着急{op}，等我确认。"),
    ("动手吧，{op}。", "若要{op}，我该如何解释这个功能？", "暂停，取消{op}这个请求。"),
)


def choice_row(raw, question, correct, rng):
    _, prompt, options = question
    keys = list(options)
    rng.shuffle(keys)
    return {"state": json.dumps({"员工原话": raw}, ensure_ascii=False), "questions": [
        {"kind": "choice", "question": prompt, "options": [options[key] for key in keys],
         "gold": keys.index(correct)}]}


def build(prior, held_texts, seed=121008):
    rng = random.Random(seed)
    rows = []
    for i in range(64):
        names = rng.sample(TRAIN_NAMES, 3)
        devices = [{"label": str(j), "product_type": 3, "display_name": n} for j, n in enumerate(names)]
        index = rng.randrange(len(names))
        named, recent = FAMILIES[i % len(FAMILIES)]
        act, explain, wait = FORMS[(i // len(FAMILIES)) % len(FORMS)]
        for ref, operation in (("named", named.format(a=names[index])), ("previous", recent)):
            raw = act.format(op=operation)
            rows.append(choice_row(raw, reference_kind_question(raw), ref, rng))
            if ref == "named":
                rows.append(choice_row(raw, named_reference_question(raw, devices), index, rng))
            for form in (explain, wait):
                raw = form.format(op=operation)
                rows.append(choice_row(raw, reference_kind_question(raw), "hold", rng))
    rows.extend(rng.sample(prior, 192))
    rng.shuffle(rows)
    texts = {json.loads(row["state"])["员工原话"] for row in rows}
    if len(rows) != 640 or not texts.isdisjoint(held_texts):
        raise ValueError("Expected 640 training rows disjoint from the evaluation utterances")
    return rows, len(texts)


def prepare(root):
    def load(name):
        return json.loads((root / name).read_bytes())

    held = {row["text"] for row in load("blind.json")}
    for name in ("fresh-language", "additional", "counterfactual", "unseen", "minimal", "transfer"):
        held.update(row[1] for row in load(name + ".json"))
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows, unique = build(prior, held)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "design.json").write_text(json.dumps({
        "steps": 176, "examples": len(rows), "unique_texts": unique, "contrast_rows": 448,
        "rehearsal_rows": 192, "no_overlap": True, "train": hashlib.sha256(train.read_bytes()).hexdigest(),
        "transfer": hashlib.sha256((root / "transfer.json").read_bytes()).hexdigest(),
    }), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
