"""Matched, synthetic utterances for the existing eight-way request-purpose adapter."""

import hashlib
import json
import random
from pathlib import Path

from home_room_request_purpose import purpose_question


def examples():
    for i, name in enumerate(("书墙灯", "茶几吊灯", "小夜灯", "岛台灯", "浴镜灯", "前门壁灯", "茶台灯带", "休闲区射灯")):
        for verb, short in (("打开", "开"), ("关掉", "关")):
            group = (
                f"留下{name}，其余照明全{short}了",
                f"{name}别动，其他的都给我{verb}",
                f"把灯统统{verb}，{name}除外",
                f"除了{name}，别的灯都帮我{short}一下",
            )[i % 4]
            direct = (f"把所有的{name}都{verb}", f"{name}全部{short}掉")[i % 2]
            yield "operate", group
            yield "operate", direct
            yield "operate", f"不要去碰{name}，只要把剩下的照明{verb}就好"
            yield "operate", (f"原本说先不动，改主意了，请马上{group}" if i % 2
                              else f"刚才那句先别操作作废，现在还是{group}吧")
            yield "operate", f"麻烦{group}，色温亮度不用动"
            yield "hold", (f"我没有叫你{group}，所有灯都保持原样" if i % 2
                           else f"谁让你{group}了？现在一盏也别改")
            yield "hold", (f"先{group}……等等，取消刚才说的，别动灯" if i % 2
                           else f"本来打算{group}，但我现在又不想动任何灯了")
            yield "hold", f"所有的{name}都别{short}，维持现状"
            yield "hold", f"先别执行‘{direct}’，等我另行通知"
            yield "help", f"有人要我{group}。我想知道具体要怎么做"
            yield "text", f"改写给客人的操作示例：{group}"
            yield "rule", f"设置一个自动化，明天下午五点再{group}"


def unseen():
    for item in ("露台地灯", "画框上面的灯", "玄关灯槽", "钢琴吊灯"):
        for verb in ("点亮", "熄灭"):
            command = f"{item}维持原状，其它的统统{verb}"
            yield "operate", command
            yield "operate", f"就{item}先不要调整，别处的灯我想现在{verb}"
            yield "operate", f"等一下，不用等了，按我说的做吧，{command}"
            yield "hold", f"别会错意了，我可不想让你{command}，什么都不用办"
            yield "hold", f"{command}，哎呀我说错了，请忽略这条，原样就好"
            yield "hold", f"请勿{verb}任何一盏{item}"
            yield "read", f"{item}现在已经{verb}了吗"
            yield "help", f"请解答下，想要{command}该按哪个键？"
            yield "text", f"把‘{command}’译成英文给我"
            yield "rule", f"帮我定下今晚九点的任务，{command}"


def encode(label, text, rng):
    state, question, choices = purpose_question(text)
    options = list(choices)
    rng.shuffle(options)
    return {"state": json.dumps(state, ensure_ascii=False), "questions": [{
        "kind": "choice", "question": question,
        "options": [choices[key] for key in options], "gold": options.index(label),
    }]}


def prepare(root):
    rng = random.Random(1217305)
    generated, transfer = list(examples()), list(unseen())
    used = {text for _, text in generated}
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    held.update(text for _, text in transfer)
    if len(used) != len(generated) or used & held or len({t for _, t in transfer}) != len(transfer):
        raise ValueError("Duplicate or overlapping synthetic utterances")
    rehearsal = {}
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        text = json.loads(row["state"])["员工原话"]
        if text and text not in held and text not in used:
            rehearsal.setdefault(text, row)
    rows = [encode(label, text, rng) for label, text in generated]
    rows.extend(rng.sample(list(rehearsal.values()), 64))
    rng.shuffle(rows)
    if len(rows) != 256 or len(transfer) != 80:
        raise ValueError("Unexpected experiment size")
    data = root / "data"
    data.mkdir()
    path = data / "train.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8", newline="\n")
    for split in ("test", "validation"):
        (data / (split + ".jsonl")).write_bytes(b"")
    design = dict(train=hashlib.sha256(path.read_bytes()).hexdigest(), no_overlap=True, steps=len(rows) // 4,
                  matched=len(generated), rehearsal=64, held=len(held), transfer=len(transfer))
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
