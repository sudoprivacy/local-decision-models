"""Create synthetic power requests and sealed tests for the offline partition model."""
from hashlib import sha256
import json
import random

from lamp_reference_partitions import labeled
from prepare_paired_lamp_turns import canonical


def examples(held):
    homes = (
        (("陶艺灯", "玄关壁光", "轨道吊灯"), ("洗墙射光", "展览灯", "橱柜灯"),
         ("书阁灯", "门边灯", "楼梯灯"))
        if held else
        (("环形灯", "玻璃吊灯", "静物照明"), ("月台灯", "展窗照明", "南墙小灯"),
         ("寝室灯", "门前照明", "北墙小灯"), ("顶棚灯", "石灯笼", "白板灯"),
         ("摆台灯", "样品灯", "橱窗照明"), ("过道灯", "餐区吊灯", "微景观灯"))
    )
    rng = random.Random(9187 if held else 8758)
    for i, (family, x, y) in enumerate(homes):
        series = [family + str(j + 1) for j in range(2 + i % 2)]
        names = [x, y, *series]
        a, b = (series[0], y) if i % 2 else (x, series[1])
        for verb, rev, sym, other in (("打开", "关闭", "+", "-"), ("关闭", "打开", "-", "+")):
            simple = verb[1] if sym == "+" else verb[0]
            opposite = rev[1] if other == "+" else rev[0]
            all_lights = dict.fromkeys(names, sym)
            others = {n: sym for n in names if n != a}
            one = {a: sym}
            same = {b: sym, a: sym}
            co = dict.fromkeys(series, sym)
            comp = {x: sym, y: sym}
            diff = {a: sym, b: other}
            tasks = [
                (f"这里的照明请一并{verb}吧", all_lights, 0),
                (f"每一盏都得{simple}，{b}也算", all_lights, 0),
                (f"只需要{a}是{simple}的", one, 0),
                (f"别改变{b}，需要{simple}的是{a}", one, 0),
                (f"{b}还有{a}一块{simple}一下", same, 0),
                (f"把这几盏{family}一起{simple}一下", co, 0),
                (f"{family}不在内，房间里的别的灯都{verb}", comp, 0),
                (f"房里的灯都{verb}，但不包含{a}", others, 0),
                (f"只有{a}不能碰，别的一律{simple}", others, 0),
                (f"{b}给我{opposite}着，{a}给我{simple}着", diff, 0),
                (f"别给我把所有灯都{verb}啊", None, 2),
                (f"如何让{a}和{b}一个{simple}一个{opposite}？", None, 2),
                (f"请给我讲讲{verb}{family}的操作办法", None, 2),
                (f"等我睡着再把除了{a}之外的灯{verb}", None, 1),
                (f"{verb}{b}，同时{a}亮度加一成", None, 3),
                (f"{verb}另一间屋里的灯", None, 3),
            ] if held else [
                (f"马上把室内照明都{verb}", all_lights, 0),
                (f"每盏灯全部{simple}起来吧", all_lights, 0),
                (f"屋里一个不漏全{simple}，{b}也一样", all_lights, 0),
                (f"{verb}{a}就行", one, 0),
                (f"只{simple}{a}，{b}别动", one, 0),
                (f"{b}保持现在这样，请{verb}{a}", one, 0),
                (f"帮忙把{b}跟{a}一并{verb}吧", same, 0),
                (f"请{verb}{a}和{b}", same, 0),
                (f"全部{family}给我{simple}一下", co, 0),
                (f"{verb}所有{family}", co, 0),
                (f"就{family}那组都{verb}吧，其他不用改动", co, 0),
                (f"除了{family}不动，其它灯请{verb}", comp, 0),
                (f"不包含{a}，剩余的灯都要{verb}", others, 0),
                (f"所有照明一起{simple}，但{a}除外", others, 0),
                (f"{a}不要动，其余的都{simple}", others, 0),
                (f"给我{verb}除{a}之外的灯", others, 0),
                (f"{verb}{a}，{rev}{b}", diff, 0),
                (f"{b}{opposite}，{a}{simple}，别的先保持", diff, 0),
                (f"先不要{verb}房间里所有的灯", None, 2),
                (f"不要{verb}{family}", None, 2),
                (f"我可没说要{verb}{a}和{b}", None, 2),
                (f"要怎么{verb}{a}以外的灯才行？", None, 2),
                (f"能教教我如何{simple}{a}、{opposite}{b}吗", None, 2),
                (f"解释一下怎样同时{verb}{family}", None, 2),
                (f"帮忙拟一条通知提醒大家{verb}所有的灯具", None, 2),
                (f"把‘{verb}{a}’翻成英文", None, 2),
                (f"过十分钟再{verb}{b}和{a}", None, 1),
                (f"从下周起，每晚九点自动{verb}{family}", None, 1),
                (f"{verb}{a}，把{b}调成半亮", None, 3),
                (f"把{a}调亮一点并且{verb}{b}", None, 3),
                (f"{verb}{family}，窗帘也动一下", None, 3),
                (f"{verb}没有登记过的户外灯", None, 3),
            ]
            for j, (text, targets, scope) in enumerate(tasks):
                order = rng.sample(names, len(names))
                yield dict(text=text + ("。" if (i + j) % 3 == 0 and not text.endswith("？") else ""),
                           names=order, scope=scope,
                           want="".join(targets.get(n, ".") for n in order) if targets else None)


def challenges():
    """Additional scope stress tests, always kept out of training."""
    for i, (family, x, y, missing) in enumerate([
        ("景观光", "藏品灯", "转角灯", "庭院吊灯"),
        ("洗漱灯", "露台灯", "阅读射灯", "卧室夜灯"),
        ("楼道灯", "水吧灯", "客厅灯", "观影灯"),
    ]):
        a, b = family + "1", family + "2"
        names = [a, x, b, y]
        if i == 2:
            names += [family + "3", family + "4"]
        for verb, rev, sym, other in (("打开", "关掉", "+", "-"), ("关掉", "打开", "-", "+")):
            tasks = [
                (f"我不想{verb}屋里的灯", None, 2),
                (f"你还记得上次是谁{verb}了{x}吗", None, 2),
                (f"想知道怎样才能让人一进来就{verb}全部灯", None, 2),
                (f"把{verb}{family}的步骤列一下", None, 2),
                (f"‘{verb}{x}同时{rev}{b}’是什么意思", None, 2),
                (f"15 秒之后再{verb}本屋灯光", None, 1),
                (f"如果窗帘已经拉上了再{verb}{a}", None, 1),
                (f"把{missing}{verb}", None, 3),
                (f"把{missing}和{x}都{verb}吧", None, 3),
                (f"请{verb}窗户", None, 3),
                (f"{verb}全部灯以后把{b}的色温设成暖色", None, 3),
                (f"先{verb}{x}再{rev}同一盏灯", None, 3),
                (f"其他灯都不动，{verb}{family}，但{a}例外",
                 {n: sym for n in names if n.startswith(family) and n != a}, 0),
                (f"{family}要{verb}，剩下的所有灯都要{rev}",
                 {n: sym if n.startswith(family) else other for n in names}, 0),
                (f"{a}不要动，{b}给我{verb}，再{rev}{x}", {b: sym, x: other}, 0),
                (f"{verb}{y}以及{a}这两个就行", {y: sym, a: sym}, 0),
            ]
            for j, (text, goals, scope) in enumerate(tasks):
                yield dict(text=text, names=names[:], scope=scope, test=j,
                           want="".join(goals.get(n, ".") for n in names) if goals else None)


def freeze(root, existing):
    train, held = list(examples(False)), list(examples(True))
    evaluation = held + list(existing)
    if {canonical(r["text"]) for r in train} & {canonical(r["text"]) for r in evaluation}:
        raise ValueError("Overlapping utterances")
    if {n for r in train for n in r["names"]} & {n for r in evaluation for n in r["names"]}:
        raise ValueError("Overlapping lamp identities")
    for r in evaluation:
        labeled(r["text"], r["names"], 0 if r["want"] else 2, r["want"])
    data = "".join(json.dumps(labeled(**r), ensure_ascii=False) + "\n" for r in train).encode()
    check = json.dumps(held, ensure_ascii=False).encode()
    spec = dict(train=sha256(data).hexdigest(), held=sha256(check).hexdigest(),
                examples=len(train), steps=len(train) // 4, held_count=len(held), no_overlap=True)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, content in (("train.jsonl", data), ("held.private.json", check),
                          ("design.json", json.dumps(spec).encode())):
        with (root / name).open("xb") as f:
            f.write(content)
    return spec
