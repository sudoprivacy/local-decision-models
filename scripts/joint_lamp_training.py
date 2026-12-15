"""Create paired, synthetic supervision for multi-question room decisions."""

import random

from freeze_lamp_pair_power import TRAIN_NAMES
from joint_lamp_decision import supervised


def training_rows(seed=132):
    rng = random.Random(seed)
    rows = []
    for i in range(64):
        names = rng.sample(TRAIN_NAMES, 4)
        a, b, c, d = names
        order = rng.sample(range(4), 4)
        shown = [names[j] for j in order]
        forward, goal, inverse, other = [
            (f"打开{a}，再关上{b}。", "+-..", f"关上{a}，再打开{b}。", "-+.."),
            (f"请保留{d}现状，让{b}和{c}亮起来，把{a}熄掉。", "-++.",
             f"请保留{d}现状，让{b}和{c}熄灭，把{a}点亮。", "+--."),
            (f"{c}点亮，剩下的熄了。", "--+-", f"{c}熄掉，剩下的点亮。", "++-+"),
            (f"只开一下{d}。", "...+", f"只关一下{d}。", "...-"),
            (f"{a}与{b}都开，另外两盏不变。", "++..", f"{a}与{b}都关，另外两盏不变。", "--.."),
            (f"熄了{b}。{d}则正好反过来。", ".-.+", f"点亮{b}。{d}则正好反过来。", ".+.-"),
            ("全屋的灯都点亮。", "++++", "全屋的灯都熄了。", "----"),
            (f"{a}别动，其他三盏都关。", ".---", f"{a}别动，其他三盏都开。", ".+++"),
        ][i % 8]
        for text, plan in ((forward, goal), (inverse, other)):
            rows.append(supervised(text, shown, 0, "".join(plan[j] for j in order)))
        delayed = (f"明天再办：{forward}", f"客人到了才需要这样做：{forward}", f"以后再安排。{forward}")
        discussion = (f"帮我改写便签：{inverse}", f"假如我想{inverse}该如何表达？", "先保持这些灯原样。")
        outside = (f"{forward}另外把窗帘打开。", f"{inverse}门外未登记的霓虹灯也要亮。",
                   f"{forward}还要把冷气调成十九度。", f"{inverse}并把{c}的色温改到三千。")
        for scope, variations in enumerate((delayed, discussion, outside), 1):
            rows.append(supervised(rng.choice(variations), shown, scope, None))
    rng.shuffle(rows)
    return rows
