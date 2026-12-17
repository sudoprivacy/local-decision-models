"""Counterfactual inventory pairs for single-lamp target and property proposals."""

from typing import NamedTuple


class LampCase(NamedTuple):
    category: str
    text: str
    action: str
    target: int
    before: bool
    names: tuple[str, ...]


def grounding_pairs(families=("玻璃灯带", "灯带", "壁灯", "柜底灯")):
    """Swap display names alone. Position, rank, and power are separate signals."""
    absent = (
        ("给我点亮靠右的那条{}", False),
        ("把左边的{}关了吧", True),
        ("开下离门近的那个{}", False),
        ("帮忙关掉靠窗那盏{}", True),
        ("右侧{}颜色暖一些", True),
        ("左边那根{}调亮一点", True),
    )
    multi = (
        ("{}一起把颜色调冷一点", "cooler"),
        ("帮忙把两盏{}都调暖一些", "warmer"),
        ("把{}一起调暗一点", "dim"),
        ("所有的{}都亮一点", "brighten"),
    )
    single = (
        ("打开{}1", "turn_on", 1),
        ("关掉{}2", "turn_off", 2),
        ("帮我点亮二号{}", "turn_on", 2),
        ("把第一条{}关了", "turn_off", 1),
        ("把{}1调冷一点", "cooler", 1),
        ("{}2调暖一些", "warmer", 2),
        ("把{}一号调暗一点", "dim", 1),
        ("给第二条{}调亮一点", "brighten", 2),
    )
    for family in families:
        for category, cases in (
            ("unmapped", ((text, "clarify", 0, before) for text, before in absent)),
            ("multiple", ((text, action, 3, True) for text, action in multi)),
            ("number", ((text, action, ref, action != "turn_on") for text, action, ref in single)),
            ("registered", (("打开右侧{}", "turn_on", 2, False), ("关闭左侧{}", "turn_off", 1, True))),
        ):
            for pattern, action, ref, before in cases:
                sides = ("左侧" + family, "右侧" + family)
                first, second = sides if category == "registered" else (family + "1", family + "2")
                for swapped in (False, True):
                    left, right = (second, first) if swapped else (first, second)
                    names = (left, "阅读灯", right, "过道灯")
                    target = (0, 4 if swapped else 1, 1 if swapped else 4, 5)[ref]
                    yield LampCase(category, pattern.format(family), action, target, before, names)
