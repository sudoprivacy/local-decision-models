"""Generate paired, synthetic household requests for the multi-question lamp adapter."""

import hashlib
import json
import random

from family_context import with_family_context
from joint_lamp_decision import supervised


def paired_turns(*, held):
    # The test rooms use both new fixture names and new sentence constructions.
    layouts = (
        [("沿墙灯", "琴谱灯", "画框灯"), ("迎客灯", "货架灯", "标牌灯"),
         ("梳妆灯", "盥洗灯", "花瓶灯")]
        if held else
        [("环廊灯", "水幕灯", "木雕灯"), ("扶手灯", "展架灯", "门楣灯"),
         ("台阶灯", "洗手台灯", "布景灯"), ("天井灯", "更衣灯", "唱片灯")]
    )
    rng = random.Random(843 if held else 842)
    for index, (family, x, y) in enumerate(layouts):
        a, b = family + "1", family + "2"
        same = [a, b] + ([family + "3"] if index % 2 else [])
        names = [x, *same, y]
        for short, other, mark, opposite in (("开", "关", "+", "-"), ("关", "开", "-", "+")):
            verb, reverse = ("打开", "关闭") if mark == "+" else ("关闭", "打开")
            pair = {x: mark, y: opposite}
            numbered = {a: mark, b: opposite}
            rest = {n: mark for n in names if n != y}
            family_goal = dict.fromkeys(same, mark)
            together = {x: mark, y: mark}
            all_lamps = dict.fromkeys(names, mark)
            tasks = [
                (f"{x}给我{short}了，{y}给我{other}了，剩下的照旧", pair, 0),
                (f"{b}要{other}着，{a}要{short}着", numbered, 0),
                (f"这几盏{family}统一{verb}，其余先放着", family_goal, 0),
                (f"{family}一块儿{short}", family_goal, 0),
                (f"唯独{y}照旧，其余灯一律{verb}", rest, 0),
                (f"麻烦{verb}{x}跟{y}这两盏就好", together, 0),
                (f"包括{y}在内的灯全部{verb}", all_lamps, 0),
                (f"先不要{verb}{family}，保持原来那样", None, 2),
                (f"怎么才能一个{short}一个{other}，比如{x}和{y}", None, 2),
                (f"把「{a}{short}、{b}{other}」转成日语", None, 2),
                (f"再等三刻钟，然后{verb}{x}和{y}", None, 1),
                (f"{verb}{y}，顺带把{x}调到三成亮", None, 3),
            ] if held else [
                (f"{a}{short}，{b}{other}", numbered, 0),
                (f"{verb}{a}并{reverse}{b}，其余按原来的", numbered, 0),
                (f"{short}{x}、{other}{y}，其它保持不变", pair, 0),
                (f"请{reverse}{y}再{verb}{x}，别的灯不用动", pair, 0),
                (f"{family}全{short}", family_goal, 0),
                (f"只把{family}{verb}，别的别动", family_goal, 0),
                (f"{y}不动，其余灯全部{verb}", rest, 0),
                (f"除了{y}，其余灯都{short}", rest, 0),
                (f"把{x}和{y}都{verb}", together, 0),
                (f"这个房间的灯连同{x}一起全{verb}", all_lamps, 0),
                (f"别{verb}所有{family}，先什么都别动", None, 2),
                (f"把「{short}{x}、{other}{y}」这句话翻译一下", None, 2),
                (f"你能解释一下如何{verb}{a}和{b}吗", None, 2),
                (f"下周一早上再{verb}{x}和{y}", None, 1),
                (f"把{x}设成暖白光，{y}{verb}", None, 3),
                (f"{verb}{x}和{y}，再把遮阳帘拉上", None, 3),
            ]
            for raw, targets, scope in tasks:
                order = rng.sample(names, k=len(names))
                plan = "".join(targets.get(n, ".") for n in order) if targets else None
                for suffix in ("", "。"):
                    yield dict(text=raw + suffix, names=order.copy(), want=plan, scope=scope)


def canonical(text):
    """Only for auditing data splits. The model always receives the complete original text."""
    return text.strip().rstrip("。！？.!?")


def freeze_pairs(root, extra=()):
    train, held = [list(paired_turns(held=test)) for test in (False, True)]
    unseen = {canonical(r["text"]) for r in held + list(extra)}
    if {canonical(r["text"]) for r in train} & unseen:
        raise ValueError("Evaluation overlaps training after punctuation removal")
    if {n for r in train for n in r["names"]} & {n for r in held for n in r["names"]}:
        raise ValueError("Repeated held-out device")
    records = []
    for r in train:
        item = supervised(r["text"], r["names"], r["scope"], r["want"])
        records.append(with_family_context(item, r["names"], "state"))
    data = ("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n").encode()
    check = json.dumps(held, ensure_ascii=False).encode()
    spec = {"steps": len(train) // 4, "examples": len(train), "held_count": len(held),
            "no_overlap": True, "train": hashlib.sha256(data).hexdigest(),
            "held": hashlib.sha256(check).hexdigest()}
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, content in [("train.jsonl", data), ("held.private.json", check),
                          ("design.json", json.dumps(spec).encode())]:
        with (root / name).open("xb") as f:
            f.write(content)
    return spec
