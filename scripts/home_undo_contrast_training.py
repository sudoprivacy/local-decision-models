"""Build an offline undo comparison from contrasted instructions and prior rehearsal rows."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from home_power_reference import named_reference_question, reference_kind_question


TRAIN_NAMES = ("青砖灯", "雨廊筒灯", "白木灯带", "挑台侧灯", "回廊灯", "书柜光带",
               "门侧吊灯", "黑石射灯", "弧顶灯", "杉木壁灯", "西角台灯", "方窗灯")
# Within a family keep the operation and the pair of names; vary what is requested now.
FAMILIES = (
    ("上回调过{a}和{b}。", "把{a}的那次撤掉", "撤销时间排最后的那次",
     "能说一下怎么{op}吗？", "要等我发消息了才{op}。", "说过要{op}，现在取消这个打算。",
     "我只想看看{a}当前开没开。"),
    ("说到{b}和{a}，", "还原{a}之前的开关变化", "把刚执行完的最后一笔倒回去",
     "我想学习怎样{op}，能说明一下步骤吗？", "明天进门时我才打算{op}。", "先保留现场，别{op}。",
     "把{a}电源直接打开。"),
    ("操作记录里有{a}也有{b}。", "把点名的{a}恢复到改动之前", "照记录的先后撤最后那条",
     "如果以后需要{op}，我应该点哪里？", "散会后再{op}。", "别人说要{op}，我说不用了。",
     "现在把{b}关上。"),
    ("刚才聊到了{b}和{a}。", "撤回落在{a}身上的开关操作", "退回刚刚完成的那一步",
     "请解释“{op}”会发生什么。", "我回办公室以后再{op}。", "不要{op}，维持原样。",
     "告诉我房间的当前照度。"),
)


def build(parent_rows, rehearsal, held_texts):
    rng = random.Random(121007)
    rows = []
    pairs = [(a, b) for a in TRAIN_NAMES for b in TRAIN_NAMES if a != b]
    for index, (a, b) in enumerate(rng.sample(pairs, 48)):
        start, named, recent, explain, later, negate, current = FAMILIES[index % len(FAMILIES)]
        prefix = start.format(a=a, b=b)
        named = named.format(a=a, b=b)
        for kind, suffix in [("named", named), ("previous", recent),
                             ("hold", explain.format(op=named)), ("hold", later.format(op=recent)),
                             ("hold", negate.format(op=named)), ("hold", explain.format(op=recent)),
                             ("previous", f"灯名都先放一边，{recent}"),
                             ("current", current.format(a=a, b=b))]:
            state, question, options = reference_kind_question(prefix + suffix)
            keys = list(options)
            rng.shuffle(keys)
            rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                {"kind": "choice", "question": question, "options": [options[k] for k in keys],
                 "gold": keys.index(kind)}]})
    _, kind_question, meanings = reference_kind_question("")
    pointer_question = named_reference_question("", [])[1]
    pointer = []
    prior_kind = {meaning: [] for meaning in meanings.values()}
    for row in parent_rows:
        task = row["questions"][0]
        if task["question"] == pointer_question:
            pointer.append(row)
        elif task["question"] == kind_question:
            prior_kind[task["options"][task["gold"]]].append(row)
    for pool in prior_kind.values():
        rows.extend(rng.sample(pool, 24))
    rows.extend(rng.sample(pointer, 96))
    assert len(rehearsal) == 64
    rows.extend(rehearsal)
    rng.shuffle(rows)
    texts = {json.loads(row["state"])["员工原话"] for row in rows}
    assert len(rows) == 640 and texts.isdisjoint(held_texts)
    return rows, len(texts)


def prepare(root):
    read = lambda name: json.loads((root / name).read_bytes())
    parent = [json.loads(line) for line in (root / "parent-train.jsonl").read_text(encoding="utf-8").splitlines()]
    frozen = {item["text"] for item in read("blind.json")}
    for name in ("fresh-language.json", "additional.json", "counterfactual.json", "unseen.json"):
        frozen.update(item[1] for item in read(name))
    rows, unique = build(parent, read("rehearsal.json"), frozen)
    dest = root / "data"
    dest.mkdir(exist_ok=True)
    train = dest / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for name in ("validation", "test"):
        (dest / (name + ".jsonl")).write_text("", encoding="utf-8")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (root / "design.json").write_text(json.dumps({
        "steps": 176, "examples": len(rows), "unique_texts": unique, "no_overlap": True,
        "contrast_rows": 384, "prior_kind_rows": 96, "prior_pointer_rows": 96,
        "rehearsal_rows": 64, "train": digest(train), "unseen": digest(root / "unseen.json")
    }), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    prepare(parser.parse_args().directory)

