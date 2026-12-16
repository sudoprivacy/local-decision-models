"""Synthetic plan comparisons for an offline joint room reviewer."""

from collections import Counter
from hashlib import sha256
import json
import random

from lamp_plan_review import supervised
from compare_lamp_final_review import counterexamples

TRAIN = (("香樟吊光", "天台壁灯", "雨棚线灯"), ("平窗灯", "画案灯", "胡桃暗灯"),
         ("取景灯", "圆桌顶光", "琴台射光"), ("舞池顶灯", "版画灯", "长桌光带"))
HELD = (("绿廊灯", "星幕灯", "木架灯条"), ("画屏顶光", "耳房灯", "迎宾光带"),
        ("榆木吊灯", "琴室筒灯", "石阶侧灯"))


def examples(held):
    rng = random.Random(8663 if held else 2795)
    for ix, (a, b, family) in enumerate(HELD if held else TRAIN):
        group = [family + str(i + 1) for i in range(2 + ix % 2)]
        names = [a, b] + group
        x, y = group[:2]
        for verb, short, op, sign in (("打开", "开", "turn_on", "+"), ("关掉", "关", "turn_off", "-")):
            active = [
                (f"劳驾把这间屋里全部照明都{short}一下", names),
                (f"这里的灯一盏也别漏，都{verb}", names),
                (f"把{family}这组都给我{short}一下呗", group),
                (f"其余灯不用动，我说的是所有{family}都{verb}", group),
                (f"留下{a}别管，剩下那些灯统统{short}了", set(names) - {a}),
                (f"{b}以外都麻烦{verb}吧", set(names) - {b}),
                (f"我需要{verb}{b}和{a}，只改这两处", [a, b]),
                (f"先把{y}跟{a}都帮我{verb}", [a, y]),
                (f"把{b}、{x}排除掉，其他灯请{verb}", set(names) - {b, x}),
                (f"除了{family}，麻烦都给我{short}一下", [a, b]),
            ] if held else [
                (f"帮我{verb}每一盏灯吧", names),
                (f"房间灯光全{short}了吧", names),
                (f"这屋灯一个不剩，全部{verb}", names),
                (f"请让所有的照明都{short}一下", names),
                (f"{family}都帮我{short}了", group),
                (f"所有{family}一起{verb}吧", group),
                (f"就把整组{family}给{short}了就行", group),
                (f"帮忙{verb}{family}，这类灯全算上", group),
                (f"把灯都{verb}，但{a}不要操作", set(names) - {a}),
                (f"单独保留{b}，其他的一律{verb}", set(names) - {b}),
                (f"{x}不用改，除此之外都{short}掉", set(names) - {x}),
                (f"让{a}维持原样，其余照明一并{verb}", set(names) - {a}),
                (f"只想让你{verb}{a}还有{b}", [a, b]),
                (f"先把{b}和{y}一起{short}了", [b, y]),
                (f"不要改{a}和{b}，其余全部{verb}", group),
                (f"{family}保留，其余的灯帮我{short}了吧", [a, b]),
            ]
            passive = [
                (f"灯先原样放着，我没说要{verb}所有灯", 2),
                (f"我暂时不考虑把{family}全{verb}", 2),
                (f"有人让我{verb}{b}和{a}，这怎么弄", 2),
                (f"把全屋灯{short}一下这句话翻译成日文", 2),
                (f"到了下班钟点才把灯都{verb}", 1),
                (f"等同事走了再把{family}都{verb}", 1),
                (f"全部灯{verb}以后把纱帘合上", 3),
                (f"{a}再亮一点，顺便{verb}{x}和{b}", 3),
            ] if held else [
                (f"你别把所有灯{verb}啊", 2),
                (f"不要{verb}{family}，完全不用动", 2),
                (f"如何同时{verb}{a}跟{b}呢", 2),
                (f"帮我写一段{verb}全部灯光的说明", 2),
                (f"晚上九点再{verb}屋里的灯", 1),
                (f"等我发话才{verb}这组{family}", 1),
                (f"把所有灯{verb}，窗帘也拉到一半", 3),
                (f"把{a}调到暖白，同时把{b}跟{x}一起{verb}", 3),
            ]
            for j, (raw, goal) in enumerate(active):
                order = rng.sample(names, len(names))
                want = "".join(sign if n in goal else "." for n in order)
                variants = list(counterexamples(order, goal, op))
                bad = variants[1 + (ix + j + int(op == "turn_on")) % (len(variants) - 1)]
                for case, selected, direction in (variants if held else (variants[0], bad)):
                    yield dict(text=raw, names=order, scope=0, want=want, targets=sorted(selected),
                               action=direction, case=case)
            for (raw, scope), targets in zip(passive, (names, group, [a, b], names, names, group, names, [b, x]),
                                             strict=True):
                yield dict(text=raw, names=rng.sample(names, len(names)), scope=scope, want=None,
                           targets=sorted(targets), action=op, case="negative")


def bundle(previous=()):
    train, test = list(examples(False)), list(examples(True))
    avoid = list(previous) + test
    if {r["text"] for r in train} & {r["text"] for r in avoid}:
        raise ValueError("Repeated test text")
    if {n for r in train for n in r["names"]} & {n for r in avoid for n in r["names"]}:
        raise ValueError("Repeated lamp names")
    rows = []
    for i, r in enumerate(train + test):
        row = supervised(**{k: v for k, v in r.items() if k != "case"})
        if (row["questions"][-1]["gold"] == 0) != (r["case"] == "exact"):
            raise ValueError("Mislabeled contrast")
        if i < len(train):
            rows.append(row)
    if len(rows) != len(train):
        raise ValueError("Split mismatch")
    random.Random(875).shuffle(rows)
    data = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in rows).encode()
    evaluation = json.dumps(test, ensure_ascii=False).encode()
    config = dict(examples=len(rows), steps=len(rows) // 4, no_overlap=True,
                  contrasts=Counter(r["case"] for r in train), held_contrasts=Counter(r["case"] for r in test),
                  train=sha256(data).hexdigest(), held=sha256(evaluation).hexdigest())
    return {"train.jsonl": data, "held.private.json": evaluation, "design.json": json.dumps(config).encode()}
