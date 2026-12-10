"""Train paired questions on the requested outcome and how to find the lamp receipt."""

import hashlib
import json
import random
from pathlib import Path

from home_power_reference import reference_kind_question, requested_response_question
from home_undo_contrast_training import TRAIN_NAMES
from home_undo_scope_training import choice_row


OPERATIONS = (
    ("还原{name}上次的电源变化", "还原房间里最后的那次电源变化"),
    ("把{name}的上一步撤回来", "把最后改过的那盏的上一步撤回来"),
    ("把{name}拨回那笔操作之前", "把时间最晚的操作往回拨一步"),
    ("退回刚才对{name}做的那一步", "退回这一屋刚才收尾的那一步"),
)
REQUESTS = (
    ("能麻烦你现在{op}吗？就按这个办。", "要是我让你{op}，你会采取哪些步骤？", "想过让你{op}，这回先算了。"),
    ("对，现在就{op}。", "能讲讲{op}在这里是什么意思吗？", "等晚餐以后我再叫你{op}。"),
    ("请动手，{op}就行。", "新人假设要{op}，帮他写一条操作说明。", "先原样放着，等我通知再{op}。"),
    ("我想让你{op}，现在开始。", "我想弄明白，倘若要{op}会发生什么？", "我不打算{op}了。"),
    ("我确认，请直接{op}。", "采访里被问到「{op}」，怎样回答合适？", "刚才说的「{op}」先缓一缓。"),
    ("现在麻烦你{op}，谢谢。", "你能举例说明{op}会涉及哪类记录吗？", "明早过来才需要{op}。"),
)


def build(prior, held_texts, seed=121009):
    rng = random.Random(seed)
    rows = []
    for family in OPERATIONS:
        for act, explain, hold in REQUESTS:
            for name in rng.sample(TRAIN_NAMES, 2):
                for kind, operation in zip(("named", "previous"), family, strict=True):
                    for outcome, form in (("act", act), ("explain", explain), ("hold", hold)):
                        raw = form.format(op=operation.format(name=name))
                        rows.append(choice_row(raw, requested_response_question(raw), outcome, rng))
                        rows.append(choice_row(raw, reference_kind_question(raw), kind if outcome == "act" else "hold", rng))
    rows.extend(rng.sample(prior, 64))
    rng.shuffle(rows)
    texts = {json.loads(row["state"])["员工原话"] for row in rows}
    if len(rows) != 640 or not texts.isdisjoint(held_texts):
        raise ValueError("Unexpected sample count or overlap with held-out text")
    return rows, len(texts)


def prepare(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    held = {row["text"] for row in read("blind")}
    for name in ("fresh-language", "additional", "counterfactual", "unseen", "minimal",
                 "transfer", "specificity", "politeness"):
        held.update(row[1] for row in read(name))
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows, unique = build(prior, held)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "design.json").write_text(json.dumps({
        "steps": 176, "examples": len(rows), "unique_texts": unique, "paired_question_rows": 576,
        "rehearsal_rows": 64, "no_overlap": True, "train": hashlib.sha256(train.read_bytes()).hexdigest(),
        "politeness": hashlib.sha256((root / "politeness.json").read_bytes()).hexdigest(),
    }), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
