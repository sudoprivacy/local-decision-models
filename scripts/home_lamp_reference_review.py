"""Contrast a numbered target with a position, group, or name on the same purpose pass.

Offline only. A review can decline proposed lamp changes but cannot add them.
"""

from home_family_review_cases import assert_disjoint, normalized
from home_lamp_grounding_cases import grounding_pairs

KINDS = ("index", "place", "many", "name")
FIELDS = ("power", "level", "temperature")
FIELD = {
    "turn_on": "power", "turn_off": "power", "dim": "level", "brighten": "level",
    "warmer": "temperature", "cooler": "temperature",
}


def examples(held=False):
    if not held:
        names = ("书架灯", "梳妆灯带", "吊轨射灯", "床头灯", "橱柜线灯", "花园灯")
        references = {
            "index": ("{}1", "{}2号", "二号{}", "第一盏{}", "第2条{}"),
            "place": ("靠窗的{}", "右边那盏{}", "门口那条{}", "左手边的{}", "离我最近的{}"),
            "many": ("全部的{}", "两盏{}", "这几条{}", "每个{}", "所有{}"),
            "name": ("{}", "客厅{}", "屋里的{}", "家里那个{}", "这盏{}"),
        }
        tasks = {
            "power": ("打开{}", "把{}关掉", "请点亮{}吧", "先把{}熄了呗"),
            "level": ("{}调亮一些", "把{}调暗一点", "调高{}亮度", "请让{}亮一点点"),
            "temperature": ("{}变冷些", "{}调暖一点", "请给{}色温加一点", "把{}的光调黄一些"),
        }
        extras = {
            ("many", "level"): ("{}一起调暗点", "把{}都弄亮一点", "{}统一加一点亮度"),
            ("many", "temperature"): ("{}一块儿调冷些", "给{}都调成暖光", "{}一起降低色温"),
            ("many", "power"): ("帮忙把{}全开上", "{}同时开一下吧", "{}一同熄灭"),
            ("hold", "hold"): ("千万别打开{}", "明天关闭所有{}", "把{}调暗这句翻译一下",
                               "我该如何把{}调亮", "她说要开启{}", "{}关了吗", "暂时不改{}的色温"),
        }
    else:
        names = ("橱窗灯带", "走廊壁灯", "吸顶灯", "画框灯")
        references = {
            "index": ("{}二号", "1号{}", "第一条{}", "{} ２", "第一个{}"),
            "place": ("挨墙那盏{}", "离门最近的{}", "左面那个{}", "右侧的{}", "旁边那条{}"),
            "many": ("那一对{}", "两根{}", "每一盏{}", "全屋所有的{}", "这俩{}"),
            "name": ("{}", "书房{}", "房间那个{}", "楼上的{}", "这儿的{}"),
        }
        tasks = {
            "power": ("你帮我开一下{}", "{}麻烦给关上呗"),
            "level": ("{}再亮一丁点", "让{}的亮度小一些"),
            "temperature": ("把{}的色调调冷一点儿", "给{}换暖点的光"),
        }
        extras = {
            ("many", "level"): ("{}亮度一起调低些", "{}一块儿亮一点好吗"),
            ("many", "temperature"): ("{}都换冷光吧", "让{}一齐暖一点儿"),
            ("many", "power"): ("把{}一齐打开呗", "{}都关掉吧"),
            ("hold", "hold"): ("{}全开要怎么说", "别动第二个{}", "等通知再打开{}", "明早只开左边的{}"),
        }
    for name in names:
        for kind, variants in references.items():
            for phrase in variants:
                for field, tasks_for_field in tasks.items():
                    for template in tasks_for_field:
                        yield kind, field, template.format(phrase.format(name))
        for (kind, field), templates in extras.items():
            for template in templates:
                yield kind, field, template.format(name)


def datasets():
    train, test = list(examples()), list(examples(True))
    replay = []
    for case in list(grounding_pairs())[::2]:
        kind = {"number": "index", "registered": "place", "unmapped": "place", "multiple": "many"}[case.category]
        # An unknown position is not a known executable target. Score only reference type.
        replay.append((kind, FIELD.get(case.action), case.text))
    assert_disjoint(train, test + replay)
    assert_disjoint(test, replay)
    if len({normalized(raw) for _, _, raw in replay}) != len(replay):
        raise ValueError("Duplicate replay request")
    return train, test, replay
