"""Offline independent review. Keep the previous output fields and parser frozen."""

from __future__ import annotations

import home_base_pair_targets as targets

VERSION = "home.shadow.dual_lamp.inventory.v2"
INVENTORY = """再核对一次整句话。
范围要逐一检查原话的每个对象，包括开头、中间和句尾。清单只列出了本房的两盏灯，不代表原话只说了这两盏。还有任何一种其他设备，或指向别的房间，范围必须选“其他”。即使三件东西共用一个动词也如此。
两项要求中，已撤销的那一项选“保留”，没撤销的那一项仍照原来的意思。前一项和后一项按原话顺序区分。让一盏熄灭、另一盏亮起，两盏都有动作，分别是“关闭”和“打开”。不能把要求关灯误当成不动它。
"""


def question(text, names):
    prompt, source, schema, limit = targets.question(text, names)
    return prompt + INVENTORY, source, schema, limit


parse = targets.parse
