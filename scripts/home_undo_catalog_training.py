"""Prepare an offline ms-swift comparison of named and chronological power-history scope."""

import hashlib
import json
import random
from pathlib import Path

from home_power_reference import catalog_scope_question, reference_kind_question, requested_response_question
from home_undo_contrast_training import TRAIN_NAMES


# Each pair mentions at least one lamp. The requested scope changes with the sentence.
CONTRASTS = (
    ("从{a}的清单中撤掉排在末尾的那条开关操作。", "我先前在看{a}的清单。这回对所有灯一起排序，末尾那条请撤走。"),
    ("不用找{b}的数据，往回调的是{a}上回的通断。", "不用锁定{b}，也不用锁定{a}，刚生效的最后一项给我反做。"),
    ("上一次是谁碰了{a}不重要，撤掉的就是它的通断操作。", "别因为我刚说过{a}就挑它，撤回刚落地的那一项。"),
    ("记得{a}后来被改过吗？请立即将它恢复成那次之前。", "提{a}是为了说明场景，请按整个屋的时间顺序反做最后一步。"),
    ("不管最后调的设备是什么，这里专指{a}上回那笔电源变更。", "不管最后调的是不是{a}，都执行撤回最后那笔电源变更。"),
    ("刚才聊天的对象是{b}。操作对象是{a}，请把它的电源往回退一笔。", "聊到了{b}和{a}。与名字无关，把刚刚生效的那次撤了。"),
    ("先在{a}的电源记录里找最新一行，按它之前的设置复原。", "我举{a}做例子而已，请对全体的末行执行回滚。"),
    ("你误会了，我要撤销{a}的那一次开关，{b}不用恢复。", "别去查{a}自己的历史；在所有设备里查最晚那次开关，把它撤销。"),
)

PASSIVE = (
    ("帮我比较一下，撤掉{a}那笔和撤整屋末笔会有什么区别？", "explain"),
    ("先不要倒回{a}的开关，保持眼下的样子。", "hold"),
    ("给同事解释“把{a}最后那次开关退掉”这句话怎么理解。", "explain"),
    ("{a}和{b}还没选好，哪一盏都先别动。", "hold"),
)


def build(prior, held, seed=121010):
    rng = random.Random(seed)
    rows = []

    def add(prompt, gold):
        state, question, options = prompt
        keys = list(options)
        rng.shuffle(keys)
        rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [{
            "kind": "choice", "question": question, "options": [options[k] for k in keys], "gold": keys.index(gold),
        }]})

    for index in range(64):
        a, b, other = rng.sample(TRAIN_NAMES, 3)
        names = [a, b, other]
        rng.shuffle(names)
        named, recent = CONTRASTS[index % len(CONTRASTS)]
        passive, passive_outcome = PASSIVE[index % len(PASSIVE)]
        for form, kind, outcome in [(named, "named", "act"), (recent, "previous", "act"), (passive, "hold", passive_outcome)]:
            text = form.format(a=a, b=b)
            mentions = {i: name for i, name in enumerate(names) if name in text}
            answer = {"named": names.index(a), "previous": "previous", "hold": "unresolved"}[kind]
            add(catalog_scope_question(text, mentions), answer)
            add(reference_kind_question(text), kind)
            add(requested_response_question(text), outcome)

    rows.extend(rng.sample(prior, 128))
    rng.shuffle(rows)
    texts = {json.loads(row["state"])["员工原话"] for row in rows}
    if len(rows) != 704 or not texts.isdisjoint(held):
        raise ValueError("Wrong training size or overlap with a held-out utterance")
    return rows, len(texts)


def prepare(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    held = {row["text"] for row in read("blind")}
    for name in ("fresh-language", "additional", "counterfactual", "unseen", "minimal",
                 "transfer", "specificity", "politeness", "mentions", "fresh-scope"):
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
        "steps": 176, "examples": len(rows), "unique_texts": unique,
        "scope_intent_outcome_rows": 576, "rehearsal_rows": 128, "no_overlap": True,
        "train": hashlib.sha256(train.read_bytes()).hexdigest(),
        "fresh_scope": hashlib.sha256((root / "fresh-scope.json").read_bytes()).hexdigest(),
    }), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
