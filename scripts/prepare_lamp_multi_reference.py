"""Supervise both immediate scope and contrasting goals for independently named lamps."""

from collections import Counter
from hashlib import sha256
import json
import random

from prepare_lamp_balanced import orientations, turns
from prepare_lamp_partitions import examples
from prepare_paired_lamp_turns import canonical


def contrasting_turns(held):
    rooms = (
        [("导视条", "试衣镜光", "资料架灯", "石阶光"),
         ("画廊线灯", "苔藓墙灯", "乐谱灯", "井道灯"),
         ("彩窗灯", "品鉴灯", "方桌光", "摄影架光")]
        if held else
        [("展台灯", "立柱照明", "茶水光", "外廊光"),
         ("卡座光", "吧台金灯", "入户槽灯", "停车位灯"),
         ("角落线灯", "试镜灯", "展品筒光", "电梯顶灯"),
         ("层板光", "船舱灯", "前厅灯柱", "园路光")]
    )
    rng = random.Random(9901 if held else 9902)
    for i, (series, u, v, absent) in enumerate(rooms):
        family = [series + str(k + 1) for k in range(2 + i % 2)]
        names = [u, v, *family]
        a, b = [(family[1], v), (u, family[0]), (u, v), (family[0], family[1])][i]
        for verb, short, reverse, sign, opposite in (
            ("打开", "开", "关闭", "+", "-"), ("关上", "关", "点亮", "-", "+")
        ):
            both = {a: sign, b: sign}
            remaining = {n: sign for n in names if n not in both}
            one, second = {a: sign}, {b: sign}
            different = {a: sign, b: opposite}
            raw = [
                (f"除了{a}、{b}之外都照旧，请把这两盏{verb}", both),
                (f"{verb}{b}与{a}就够啦，其他保持", both),
                (f"我希望{a}跟{b}现在都{short}起来，其余的别改了", both),
                (f"能不能把{a}以及{b}给{verb}呀", both),
                (f"只要你把{b}和{a}{short}一下，不需要做别的", both),
                (f"没点名的不碰，{b}、{a}同时{verb}", both),
                (f"留住{b}还有{a}的现状，别的照明都请{verb}", remaining),
                (f"把其余的全{verb}，{a}跟{b}不算", remaining),
                (f"说下啊，{b}别去动，方便把{a}给{verb}吗", one),
                (f"{a}照旧吧，{b}现在{short}了就行", second),
                (f"我讲的是{a}，给我{verb}，{b}维持现状啊", one),
                (f"{verb}{a}，至于{b}请{reverse}", different),
                (f"先什么都不做，不急着{verb}{a}或{b}", 2),
                (f"门一开才需要{verb}{b}和{a}", 1),
                (f"我不是要{verb}{b}和{a}，不要改", 2),
                (f"在哪个页面可以把{a}连同{b}一起{verb}", 2),
                (f"写个提醒：{verb}{a}还有{b}", 2),
                (f"只要{verb}{a}以及{absent}", 3),
                (f"{b}调到暖色，{a}帮我{verb}", 3),
                (f"把{a}和{b}{verb}，卷帘拉一半", 3),
            ] if held else [
                (f"麻烦{verb}{a}跟{b}就行，没说的都不改", both),
                (f"这回只想让{b}和{a}同时{short}一下，其他灯不用", both),
                (f"要{short}的只有两个地方，{a}、{b}，余下的维持", both),
                (f"别去动另外几盏，现在请{verb}{b}还有{a}", both),
                (f"把{b}跟{a}都{short}了行不，别的就先那样", both),
                (f"劳驾给我{verb}{a}，{b}也一样", both),
                (f"留下{a}和{b}两处不改，给我把其他照明都{verb}", remaining),
                (f"我想全部{short}了，但跳过{b}和{a}", remaining),
                (f"我只让你{verb}{a}，没说要改{b}", one),
                (f"{verb}{b}，可千万别把{a}一起{short}了", second),
                (f"{b}保留，能把{a}给{short}了吗", one),
                (f"{a}和{b}不要一样，{a}{verb}而{b}{reverse}", different),
                (f"别{verb}{a}跟{b}，哪个也不要动", 2),
                (f"等会儿我再说，届时才{verb}{a}和{b}", 1),
                (f"我说先别把{b}和{a}都{short}了，暂缓", 2),
                (f"给我讲讲{verb}{a}以及{b}的方法", 2),
                (f"把「{a}与{b}一起{verb}」改成书面语", 2),
                (f"我就要你{verb}{absent}跟{a}这两盏，别的别碰", 3),
                (f"把{b}的亮度降至四成，{a}同时{verb}", 3),
                (f"{verb}{a}和{b}再关窗帘，其他照明别动", 3),
            ]
            for text, goals in raw:
                order = rng.sample(names, len(names))
                control = isinstance(goals, int)
                yield dict(text=text, names=order, scope=goals if control else 0,
                           want=None if control else "".join(goals.get(n, ".") for n in order))


def bundle(extra=()):
    training = list(contrasting_turns(False))
    held = list(contrasting_turns(True))
    previous = list(examples(False)) + list(turns(False))
    evaluation = held + list(extra)
    pooled = previous + training
    if {canonical(r["text"]) for r in pooled} & {canonical(r["text"]) for r in evaluation}:
        raise ValueError("Repeated evaluation utterance")
    if {n for r in pooled for n in r["names"]} & {n for r in evaluation for n in r["names"]}:
        raise ValueError("Repeated evaluation lamp")
    for item in held:
        list(orientations(item))
    rows = [v for r in training for v in orientations(r)]
    random.Random(5501).shuffle(rows)
    data = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in rows).encode()
    test = json.dumps(held, ensure_ascii=False).encode()
    config = dict(examples=len(rows), steps=len(rows) // 4, held_count=len(held), no_overlap=True,
                  scopes=dict(Counter(r["scope"] for r in training)), train=sha256(data).hexdigest(),
                  held=sha256(test).hexdigest())
    return {"train.jsonl": data, "held.private.json": test, "design.json": json.dumps(config).encode()}
