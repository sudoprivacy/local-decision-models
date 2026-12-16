"""Paired discovery orders and scope-only hard negatives for the lamp partition adapter."""

from collections import Counter
from hashlib import sha256
import json
import random

from lamp_reference_partitions import labeled
from prepare_lamp_partitions import examples
from prepare_paired_lamp_turns import canonical


def turns(held):
    layouts = (
        [("接待照明", "角柜灯", "织物吊灯", "路牌灯"),
         ("导览灯", "侧厅壁灯", "床尾光", "楼上灯"),
         ("长廊灯", "屏风照明", "茶几吊灯", "前台灯")]
        if held else
        [("高台灯", "茶座灯", "临窗壁灯", "景区灯"),
         ("水池灯", "壁龛光", "休息区灯", "店外灯"),
         ("光栅灯", "茶台吊灯", "柜前照明", "地下灯"),
         ("入口射光", "大堂灯", "换鞋灯", "户外光")]
    )
    rng = random.Random(20481 if held else 20482)
    for i, (family, x, y, absent) in enumerate(layouts):
        series = [family + str(n + 1) for n in range(2 + i % 2)]
        names = [*series, x, y]
        a, b = ((x, series[0]), (series[1], y), (x, y), (series[1], series[0]))[i]
        for verb, short, opposite, mark, other in (
            ("打开", "开", "关掉", "+", "-"), ("关掉", "关", "打开", "-", "+")
        ):
            both = {a: mark, b: mark}
            rest = {n: mark for n in names if n not in both}
            room = dict.fromkeys(names, mark)
            leave = {n: mark for n in names if n != y}
            group = dict.fromkeys(series, mark)
            split = {a: mark, b: other}
            # Explicit goals, including the lamps to leave untouched, use the full ballot.
            # Compound requests outside this role should not teach a false power target.
            prompts = [
                (f"把{a}、{b}这俩给我{short}了呗", both),
                (f"现在{verb}{b}，连同{a}一块儿", both),
                (f"只需要{verb}{a}加{b}，别处不改", both),
                (f"其他照明都不用动，我只要{a}跟{b}都{short}上", both),
                (f"{b}和{a}维持原状，余下都{verb}", rest),
                (f"两个要求，{a}{verb}，{b}{opposite}", split),
                (f"{y}不要管，另几盏全部{verb}", leave),
                (f"请把照明都{verb}，除了{y}那一盏", leave),
                (f"就{short}这组{family}，剩余的不变", group),
                (f"{family}都帮忙{short}掉吧", group),
                (f"每一处照明现在都{verb}", room),
                (f"仅仅{verb}{a}就好，别管{b}", {a: mark}),
                (f"现在不要去{verb}任何一盏", 2),
                (f"所有的灯都不准{short}，先维持", 2),
                (f"{a}跟{b}都不用{short}，其他也不动", 2),
                (f"等人到了，把{a}跟{b}一同{verb}", 1),
                (f"怎么才能让{a}还有{b}都{short}起来", 2),
                (f"只需要你说说把{family}都{verb}会怎样", 2),
                (f"{b}给我{verb}，另外让{a}亮到一半", 3),
                (f"{a}与{absent}两个灯都{verb}", 3),
            ] if held else [
                (f"这两盏就可以，{verb}{a}和{b}吧", both),
                (f"{b}、{a}全{short}，其余的保持原来那样", both),
                (f"只用把{b}跟{a}一块儿{verb}，不用改其他灯", both),
                (f"麻烦把{a}还有{b}都{short}一下", both),
                (f"保留{a}和{b}不变，别的照明统统{verb}", rest),
                (f"把{a}{verb}的同时要将{b}{opposite}", split),
                (f"{y}保持不动，所有其他灯请给我{verb}", leave),
                (f"灯都要{short}一下，{y}不用", leave),
                (f"只{short}{family}，别的灯保持不变", group),
                (f"我要把所有的{family}一起{verb}", group),
                (f"整个屋子的灯都请{verb}吧", room),
                (f"{b}不用碰，{verb}{a}就行了", {a: mark}),
                (f"所有的照明都别{short}啊", 2),
                (f"屋里的灯统统不要{verb}", 2),
                (f"我没让你把{a}和{b}都{short}了", 2),
                (f"明天下班以后才把{b}和{a}{verb}", 1),
                (f"写下怎么同时{verb}{a}和{b}", 2),
                (f"能看一下{family}都{short}着没有吗", 2),
                (f"给{a}调到三成亮度，并{verb}{b}", 3),
                (f"{verb}{absent}和{b}这两盏吧", 3),
            ]
            for text, targets in prompts:
                order = rng.sample(names, len(names))
                if isinstance(targets, int):
                    yield dict(text=text, names=order, scope=targets, want=None)
                else:
                    yield dict(text=text, names=order, scope=0,
                               want="".join(targets.get(n, ".") for n in order))


def orientations(row):
    for rev in (False, True):
        names = row["names"][::-1] if rev else row["names"]
        want = row["want"]
        out = labeled(row["text"], names, row["scope"], want[::-1] if rev and want else want)
        if row["scope"]:
            out["questions"] = out["questions"][:1]
        yield out


def bundle(extra=()):
    training = list(turns(False))
    unseen = list(turns(True))
    evaluation = unseen + list(extra)
    pooled = training + list(examples(False))
    if {canonical(r["text"]) for r in pooled} & {canonical(r["text"]) for r in evaluation}:
        raise ValueError("Overlapping text")
    if {n for r in pooled for n in r["names"]} & {n for r in evaluation for n in r["names"]}:
        raise ValueError("Overlapping names")
    for item in unseen:
        list(orientations(item))
    samples = [view for row in training for view in orientations(row)]
    random.Random(96937).shuffle(samples)
    if len(samples) % 4:
        raise ValueError("Incomplete gradient batch")
    payload = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in samples).encode()
    held = json.dumps(unseen, ensure_ascii=False).encode()
    design = dict(examples=len(samples), steps=len(samples) // 4, held_count=len(unseen), no_overlap=True,
                  scopes=dict(Counter(r["scope"] for r in training)),
                  train=sha256(payload).hexdigest(), held=sha256(held).hexdigest())
    return {"train.jsonl": payload, "held.private.json": held, "design.json": json.dumps(design).encode()}
