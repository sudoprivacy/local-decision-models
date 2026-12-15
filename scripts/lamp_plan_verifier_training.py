"""Generate paired positive, non-command and missing-plan examples for whole-room review."""

import json
import random

from compare_complete_lamp_plans import verification_question
from freeze_lamp_pair_power import TRAIN_NAMES


def training_rows(seed=131):
    rng = random.Random(seed)
    rows = []
    for i in range(80):
        names = rng.sample(TRAIN_NAMES, 4)
        a, b, c, d = names
        display = rng.sample(names, 4)
        texts = [
            (f"打开{a}，再关掉{b}。", "+-..", f"关掉{a}，再打开{b}。", "-+.."),
            (f"{b}和{c}都帮我亮起来，{d}灭了，{a}别动。", ".++-",
             f"{b}和{c}都熄了，{d}需要亮着，{a}别动。", ".--+"),
            (f"{d}开，其他三盏关。", "---+", f"{d}关，其他三盏开。", "+++-"),
            (f"仅{b}熄掉。", ".-..", f"仅{b}开启。", ".+.."),
            ("请把现在这屋内的灯全灭。", "----", "请把这间屋的灯统统点亮。", "++++"),
        ]
        raw, first, opposite, other = texts[i % len(texts)]
        goal = "".join(first[names.index(n)] for n in display)
        inverse = "".join(other[names.index(n)] for n in display)
        alternatives = [goal, inverse]
        # Alternatives deliberately omit, add or change a single member.
        neighbors = sorted({goal[:j] + v + goal[j + 1:] for j in range(4) for v in "+-."
                            if v != goal[j]} - {goal, inverse, "...."})
        alternatives.extend(rng.sample(neighbors, 3))
        negative = [
            f"给我翻译这句话：{raw}", f"明天这个时间再做这件事：{raw}",
            f"客户回来时才照这个办：{raw}", f"尚未决定要不要这样做：{raw} 先放着。",
            f"{raw} 还要拉开窗帘。", f"{raw} 再开一下屋外未登记的门楣灯。",
            f"我要你记下这段交接内容：{raw}", f"先预览一下这个操作：{raw}",
        ][i % 8]
        for text, offered, answer in [
            (raw, alternatives[:4], goal),
            (negative, alternatives[:4], None),
            (opposite, alternatives[:4], inverse),
            (raw, alternatives[1:], None),
        ]:
            choices = list(offered) + [None]
            rng.shuffle(choices)
            state, question = verification_question(text, display, choices)
            rows.append(dict(state=json.dumps(state, ensure_ascii=False),
                             questions=[dict(question, gold=choices.index(answer))]))
    rng.shuffle(rows)
    return rows
