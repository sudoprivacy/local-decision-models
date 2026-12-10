"""Generate a bounded ms-swift comparison on direct instructions, undo, and questions."""
import hashlib
import json
import random
from pathlib import Path

from home_power_speech import operation_question
from home_undo_contrast_training import TRAIN_NAMES
from home_undo_proposal_training import FORMS, frozen_examples
from home_undo_speech_pairs import cases


NOW = (
    "{op}", "请{op}吧", "直接{op}就好", "能帮我{op}吗？现在做",
    "我明白了，你来{op}", "我希望你马上{op}，不用再介绍步骤", "能不能替我{op}，动手吧",
    "你刚才说可以{op}。那就做。",
)
HOW = (
    "怎么{op}", "如何{op}", "怎样{op}呢", "如果要{op}该咋办",
    "{op}的方法是什么", "能说说要怎样{op}吗", "教教我怎么{op}", "我该如何自己{op}",
    "我想了解{op}会出现什么结果", "你刚才说可以{op}。要怎么做？", "怎样才能{op}，先讲讲",
    "有没有办法{op}？我在看说明书", "新人问我「{op}」是什么意思", "举例说明怎么{op}",
    "要是想{op}，得先做些什么", "请告诉我{op}是怎么一回事",
)
DEFER = (
    "我还没说要{op}", "先不忙着{op}", "我考虑一下要不要{op}", "刚说的{op}不用做了",
    "等我说开始再{op}", "别{op}，我想先等等", "明早有需要才{op}", "改主意了，{op}就算了",
)


def build(parent_rows, held, seed=121012):
    rng = random.Random(seed)
    utterances = []
    for i in range(64):
        named, last, on, off = (v.format(a=TRAIN_NAMES[i % len(TRAIN_NAMES)]) for v in FORMS[i % len(FORMS)])
        operations = (named, last, on, off)
        for op, label in zip(operations, ("review_restore", "review_restore", "turn_on", "turn_off"), strict=True):
            utterances.append((NOW[i // 8].format(op=op), label))
        for j in range(3):
            form = HOW[(i + 5 * j) % len(HOW)]
            utterances.append((form.format(op=operations[(i // 2 + j) % 4]), "question"))
        for j in range(2):
            form = DEFER[(i + 3 * j) % len(DEFER)]
            utterances.append((form.format(op=operations[(i // 4 + j) % 4]), "hold"))
    rows = []
    for text, label in utterances:
        state, question, choices = operation_question(text)
        keys = list(choices)
        rng.shuffle(keys)
        rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [{
            "kind": "choice", "question": question, "options": [choices[k] for k in keys], "gold": keys.index(label),
        }]})
    rows.extend(rng.sample(parent_rows, 128))
    rng.shuffle(rows)
    texts = {json.loads(row["state"])["员工原话"] for row in rows}
    if len(rows) != 704 or not texts.isdisjoint(held):
        raise ValueError("Training size or holdout separation check failed")
    return rows, len(texts)


def prepare(root):
    evaluation = json.loads((root / "evaluation-rows.private.json").read_bytes())
    held = {r["text"] for r in evaluation} | {t for t, _ in frozen_examples()} | {t for t, _ in cases()}
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows, unique = build(prior, held)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for name in ("validation", "test"):
        (data / (name + ".jsonl")).write_bytes(b"")
    (root / "design.json").write_text(json.dumps({"steps": 176, "examples": len(rows), "unique_texts": unique,
        "no_overlap": True, "train": hashlib.sha256(train.read_bytes()).hexdigest(),
        "held": hashlib.sha256(json.dumps(sorted(held), ensure_ascii=False).encode()).hexdigest()}), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
