"""Build the DGX LoRA relation/reference contrast from disjoint synthetic rooms."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from home_lamp_relation import reference_options, relation_questions, resolve


TRAIN_NAMES = [
    ("折扇灯", "松墨灯", "白瓷灯"), ("榆影灯", "书脊灯", "鬓角灯"),
    ("银扣灯", "丝绒灯", "三棱灯"), ("陶轮灯", "羽簇灯", "条纹灯"),
]
HOLD_NAMES = [("树芯灯", "绣球灯", "溪床灯"), ("滴水灯", "棋盘灯", "朱砂灯")]
# A reference in a tutorial or postponed command is still a reference. Whether
# to act at all is a separate target presented to the model in the same batch.
TRAIN = [
    ("all", "empty", "给整间屋里的照明统一{v}，一盏也别落下。"),
    ("all", "empty", "每一盏灯都{v}，这里没有例外。"),
    ("only", "one", "其他一切照旧，就让{a}{v}。"),
    ("only", "one", "本次列入的是{a}，请直接{v}。"),
    ("except", "one", "{a}维持，名单以外其余的灯都{v}。"),
    ("except", "one", "凡是这间屋里的照明都{v}，唯独把{a}留在原状。"),
    ("only", "family", "把全套{f}一起{v}吧，别的先留着。"),
    ("except", "family", "这回先不要改{f}这一类，屋里除此之外的灯都{v}。"),
    ("only", "pair", "只要{a}跟{b}{v}，后面没有别的。"),
    ("only", "pair", "把{b}、{a}这两盏一并{v}，其他维持。"),
    ("except", "pair", "{a}、{b}不要改，没点到名的全给我{v}。"),
    ("except", "pair", "全屋{v}，要给{b}和{a}留个例外。"),
    ("none", "one", "以后我说到家时才{v}{a}，这次只讨论这条设置。"),
    ("none", "pair", "先别{v}{a}和{b}，等我最后确认。"),
    ("none", "family", "帮我讲讲{f}该怎么一起{v}，只要操作说明。"),
    ("none", "empty", "暂时不必把全屋都{v}，等会儿再决定。"),
]
HOLD = [
    ("all", "empty", "麻烦把这一屋子的灯统统{v}。"),
    ("only", "one", "{a}单独{v}就行。"), ("except", "one", "留住{a}，全屋余下照明请{v}。"),
    ("only", "family", "全套{f}请{v}，其他不要跟着动。"),
    ("except", "family", "如果属于{f}就维持，其余现在都{v}。"),
    ("only", "pair", "请让{a}和{b}同时{v}，范围就这两处。"),
    ("except", "pair", "保留{b}以及{a}，除此以外都{v}。"),
    ("none", "pair", "我在写{a}和{b}一起{v}的教程，只想知道步骤。"),
]


def examples(rooms, templates, rng):
    for family, left, right in rooms:
        lamps = [family + "1", family + "2", left, right]
        for i, (relation, kind, template) in enumerate(templates):
            a = lamps[i % 4]
            b = lamps[(i + 2) % 4]
            reference = {"empty": [], "one": [a], "family": lamps[:2], "pair": [a, b]}[kind]
            for verb, action in [("打开", "turn_on"), ("关闭", "turn_off")]:
                text = template.format(a=a, b=b, f=family, v=verb)
                yield text, rng.sample(lamps, len(lamps)), relation, tuple(sorted(reference)), kind, action


def prepare(root, earlier_cases, rehearsal):
    rng = random.Random(121127)
    suites = json.loads(earlier_cases.read_bytes())
    if "unseen_r27" in suites:
        raise ValueError("Expected the baseline evaluation split")
    fresh = []
    for text, names, relation, reference, kind, action in examples(HOLD_NAMES, HOLD, rng):
        scope = {"all": "all", "none": "passive"}.get(relation, relation)
        if relation in ("only", "except") and kind in ("pair", "family"):
            scope = kind if relation == "only" else "except_" + kind
        chosen = resolve(names, relation, reference)
        fresh.append({"text": text, "names": names, "scope": scope,
                      "expected": {n: action if n in chosen else "preserve" for n in names}})
    suites["unseen_r27"] = fresh
    held = [c for suite in suites.values() for c in suite]
    held_text = {c["text"] for c in held}
    held_names = {n for c in held for n in c["names"]}
    rows = []
    for text, names, relation, reference, _, _ in examples(TRAIN_NAMES, TRAIN, rng):
        if text in held_text or not held_names.isdisjoint(names):
            raise ValueError("Training overlaps evaluation")
        for (state, question, choices), label in zip(relation_questions(text, names, reference_options(names)),
                                                     (relation, reference), strict=True):
            order = rng.sample(list(choices), len(choices))
            rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                {"kind": "choice", "question": question, "options": [choices[k] for k in order],
                 "gold": order.index(label)}]})
    extra = rng.sample([json.loads(line) for line in rehearsal.read_bytes().splitlines()], 64)
    if any((json.loads(row["state"]).get("员工原话") or json.loads(row["state"]).get("用户原话")) in held_text
           for row in extra):
        raise ValueError("Rehearsal overlaps evaluation")
    rows.extend(extra)
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir()
    train = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    (data / "train.jsonl").write_bytes(train)
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    wire = json.dumps(suites, sort_keys=True, ensure_ascii=False).encode()
    (root / "held.private.json").write_bytes(wire)
    (root / "design.json").write_text(json.dumps({
        "examples": len(rows), "rehearsal_rows": len(extra), "steps": len(rows) // 4, "no_overlap": True,
        "train": hashlib.sha256(train).hexdigest(), "held": hashlib.sha256(wire).hexdigest(),
        "held_sizes": {k: len(v) for k, v in suites.items()},
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "earlier_cases", "rehearsal"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.earlier_cases, args.rehearsal)
