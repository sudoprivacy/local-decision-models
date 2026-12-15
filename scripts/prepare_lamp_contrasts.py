"""Freeze synthetic lamp pairs with opposite directions and text-only counterexamples."""

import argparse
import json
import random
from pathlib import Path

from prepare_numbered_families import freeze_contrast


def contrast_rows(*, held):
    schemas = (
        [("廊桥灯", "值班灯", "雨棚灯"), ("餐边灯", "石台灯", "酒架灯"),
         ("展墙灯", "模型灯", "休息灯"), ("雕塑灯", "梯口灯", "挂画灯")]
        if held else
        [("柜脚灯", "吊环灯", "檐角灯"), ("柱面灯", "接待灯", "洗手灯"),
         ("池边灯", "过道灯", "立柱灯"), ("阅览灯", "走道灯", "角落灯"),
         ("壁龛灯", "陈列灯", "橱顶灯"), ("花坛灯", "车道灯", "步道灯"),
         ("讲台灯", "门边灯", "照画灯"), ("檐边灯", "中岛灯", "大门灯")]
    )
    rng = random.Random(1812 if held else 1811)
    for j, (family, left, right) in enumerate(schemas):
        numbered = [family + str(n + 1) for n in range(2 + j % 2)]
        names = [*numbered, left, right]
        if j % 4 == 3:
            names.append(("地柜灯" if held else "高柜灯") + str(j))
        rng.shuffle(names)
        a, b = numbered[:2]
        for verb, symbol, other_verb, inverse in (("开", "+", "关", "-"), ("关", "-", "开", "+")):
            full, opposite = ("打开", "关闭") if symbol == "+" else ("关闭", "打开")
            all_lamps = dict.fromkeys(names, symbol)
            same = dict.fromkeys(numbered, symbol)
            exclude = {n: symbol for n in names if n != right}
            pair = {left: symbol, right: inverse}
            digits = {a: symbol, b: inverse}
            combined = {**same, left: inverse}
            examples = (
                [
                    (f"就{family}这一组，全部给我{verb}了吧。", same),
                    (f"{right}不要调整，把剩下的照明一齐{full}。", exclude),
                    (f"{left}也在内，每一盏都{verb}。", all_lamps),
                    (f"{left}给我{verb}，{right}则{other_verb}，此外不动。", pair),
                    (f"先{opposite}{right}，同时帮忙{full}{left}。", pair),
                    (f"{b}我想{other_verb}，{a}我想{verb}。", digits),
                    (f"给我把{family}一并{full}，顺便{opposite}{left}。", combined),
                    (f"{family}都{verb}的步骤能说说么？", None),
                    (f"‘{left}{verb}，{right}{other_verb}’这句话帮忙校对。", None),
                    (f"{right}和{left}暂时都不用{verb}，一切照旧。", None),
                    (f"过两个钟头再{full}{a}和{b}。", None),
                    (f"我说的是查询{left}有没有{verb}，不用去按开关。", None),
                ] if held else [
                    (f"{family}一律{verb}", same),
                    (f"仅把{family}{full}，除此之外都保持。", same),
                    (f"{family}整组{verb}掉" if symbol == "-" else f"{family}整组{verb}起来", same),
                    (f"除了{right}保持不动，其他照明都{full}！", exclude),
                    (f"留着{right}不管，剩余的全{verb}。", exclude),
                    (f"这儿灯都{full}，连{left}也一起。", all_lamps),
                    (f"{a}{verb}、{b}{other_verb}", digits),
                    (f"请{opposite}{b}再{full}{a}，剩下的都不变。", digits),
                    (f"{verb}{left}，{other_verb}{right}，另外的保持。", pair),
                    (f"{full}{left}并且{opposite}{right}。", pair),
                    (f"{left}{other_verb}，同时{family}都{verb}。", combined),
                    (f"只需要解释如何{full}{left}并{opposite}{right}。", None),
                    (f"记下这句口令「{a}{verb}、{b}{other_verb}」", None),
                    (f"现在别把{family}全部{full}。", None),
                    (f"天亮后{full}{left}，再{opposite}{right}。", None),
                    (f"帮忙查下{a}和{b}是不是都{verb}了？", None),
                ]
            )
            for text, goals in examples:
                want = "".join(goals.get(name, ".") for name in names) if goals else None
                yield dict(text=text, names=list(names), want=want, suite="lamp_contrast")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(freeze_contrast(args.output, json.loads(args.training.read_bytes()),
                                     json.loads(args.evaluation.read_bytes()), contrast_rows)))
