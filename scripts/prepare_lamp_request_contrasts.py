"""Synthetic continuations of the lamp partition task. No field commands or inference rules."""

import json
import random
from hashlib import sha256

from lamp_reference_partitions import labeled
from prepare_lamp_partitions import examples
from prepare_paired_lamp_turns import canonical


def contrasts(*, held):
    """Both directions, including reachability, preservation and non-execution contrasts."""
    layouts = (
        (("灯槽光", "化妆镜灯", "东廊灯", "台阶射光"),
         ("乐谱照明", "柜底照明", "招牌灯", "外廊光"),
         ("窗台灯", "饰品灯", "阅览台灯", "花园灯"))
        if held else
        (("地台灯", "矮柜灯", "门柱灯", "吊柜光"),
         ("展位灯", "看板灯", "标志光", "走道壁光"),
         ("黑板灯", "花架灯", "试衣灯", "天棚灯"),
         ("氛围光", "山墙灯", "吧椅灯", "旋梯灯"))
    )
    rng = random.Random(71931 if held else 1741)
    for i, (family, a, b, absent) in enumerate(layouts):
        group = [family + str(k + 1) for k in range(2 + i % 3)]
        names = [a, *group, b]
        x = group[i % len(group)]
        y = b if i % 2 else a
        for verb, short, goal, reverse, opposite in (
            ("打开", "开", "+", "关掉", "-"), ("关掉", "关", "-", "打开", "+")
        ):
            room = dict.fromkeys(names, goal)
            same = {x: goal, y: goal}
            only = {y: goal}
            series = dict.fromkeys(group, goal)
            leave = {n: goal for n in names if n != x}
            mixed = {y: goal, x: opposite}
            subset = {n: goal for n in group if n != x}
            # Integer labels here describe the kind of non-power request. Mappings are complete plans.
            tasks = [
                (f"请把照明电源统统{verb}吧", room),
                (f"所有光源都{short}一下，连{y}也算进去", room),
                (f"就让{y}处于{short}的状态就好了", only),
                (f"不许动{x}，只要把{y}{verb}就行", only),
                (f"把{y}加上{x}一起给我{verb}吧", same),
                (f"仅{family}这一组，麻烦全部{verb}", series),
                (f"房间其余灯保持原来那样，只要{short}{family}", series),
                (f"所有的{family}能一并{verb}么", series),
                (f"就{x}这盏别{short}，把剩下的全{verb}", leave),
                (f"都给我{short}一下，唯独{x}照旧", leave),
                (f"{family}整组都{verb}，扣除{x}，别的保持", subset),
                (f"除开{family}那一组，其他请{verb}", {a: goal, b: goal}),
                (f"把{x}{reverse}，顺便{verb}{y}", mixed),
                (f"我这儿每一盏都别{short}啊", 2),
                (f"这些灯都不用{verb}啦", 2),
                (f"一个都不准{short}，谢谢", 2),
                (f"暂时不用把{y}和{x}{verb}", 2),
                (f"全套{family}都先不要{short}", 2),
                (f"如何才能同时{verb}{y}又{reverse}{x}", 2),
                (f"帮我写一句‘{verb}{family}’的提醒", 2),
                (f"看下{y}和{x}是否全{short}了", 2),
                (f"把{family}统统{verb}，等散会以后再做", 1),
                (f"把{absent}跟{y}一起{verb}一下", 3),
                (f"麻烦{verb}{y}外加把{x}改为百分之六十亮度", 3),
            ] if held else [
                (f"这会儿屋子里的每盏灯都{short}了吧", room),
                (f"照明全部{verb}，{y}也要一起", room),
                (f"就{short}{y}这一盏", only),
                (f"{y}得是{short}的才行", only),
                (f"先别碰{x}，我只想让你{verb}{y}", only),
                (f"{y}还有{x}一起给我{short}了吧", same),
                (f"{x}和{y}都要{short}起来", same),
                (f"只要{verb}{family}那几盏就好了", series),
                (f"这组{family}一块给我{short}下", series),
                (f"{family}都{short}一下吧，剩下的先别碰", series),
                (f"别{short}{x}，其他照明全{short}", leave),
                (f"房间的灯统一{verb}，不要包含{x}", leave),
                (f"只有{x}不用{short}，剩下灯都{verb}", leave),
                (f"除掉{x}，其余的{family}都{verb}，其他灯维持原样", subset),
                (f"整组{family}不算，其他灯给我{verb}", {a: goal, b: goal}),
                (f"{y}请{verb}，{x}则{reverse}", mixed),
                (f"室内所有灯都别{short}了啊", 2),
                (f"这些照明灯都不要{verb}", 2),
                (f"全部的灯都不用{short}了吧", 2),
                (f"灯一个也别{short}，维持现状", 2),
                (f"不要去{verb}{x}或者{y}", 2),
                (f"{family}都别给我{short}起来", 2),
                (f"如何同时{verb}{x}并{reverse}{y}呢", 2),
                (f"帮我写个教程，怎么{verb}{family}", 2),
                (f"帮我看下{y}现在{short}着没", 2),
                (f"请在晚会结束后{verb}除{x}以外的照明", 1),
                (f"麻烦统一{verb}{family}，要等明天再做", 1),
                (f"把{absent}和{y}都{verb}", 3),
                (f"请{verb}{y}、{absent}", 3),
                (f"{verb}{x}，还要把{y}调至四成亮", 3),
                (f"把{x}调暖，然后{verb}{y}", 3),
                (f"{verb}所有照明，窗帘也拉到一半", 3),
            ]
            for j, (text, label) in enumerate(tasks):
                order = rng.sample(names, len(names))
                power = isinstance(label, dict)
                yield dict(text=text + ("。" if (i + j) % 4 == 1 else ""), names=order,
                           scope=0 if power else label,
                           want="".join(label.get(n, ".") for n in order) if power else None)


def bundle(extra=()):
    # Keep old examples for rehearsing capabilities, never to estimate gains.
    rng = random.Random(3750)
    original = list(examples(False))
    train = list(contrasts(held=False)) + rng.sample(original, 64)
    rng.shuffle(train)
    held = list(contrasts(held=True))
    validation = held + list(extra)
    training = train + original
    if {canonical(r["text"]) for r in training} & {canonical(r["text"]) for r in validation}:
        raise ValueError("Overlapping text")
    if {n for r in training for n in r["names"]} & {n for r in validation for n in r["names"]}:
        raise ValueError("Overlapping lamp names")
    for r in validation:
        labeled(r["text"], r["names"], 0 if r["want"] else 2, r["want"])
    if len(train) % 4:
        raise ValueError("Incomplete training batch")
    data = "".join(json.dumps(labeled(**row), ensure_ascii=False) + "\n" for row in train).encode()
    check = json.dumps(held, ensure_ascii=False).encode()
    spec = dict(train=sha256(data).hexdigest(), held=sha256(check).hexdigest(),
                examples=len(train), steps=len(train) // 4, held_count=len(held), no_overlap=True)
    return {"train.jsonl": data, "held.private.json": check, "design.json": json.dumps(spec).encode()}
