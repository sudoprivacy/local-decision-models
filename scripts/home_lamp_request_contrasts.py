"""Synthetic comparisons for what one lamp's proposed power change would accomplish."""

from home_family_review_cases import normalized

TRAIN_NAMES = ("茶室轨道灯", "阅览角吊灯2", "展台壁灯", "前厅筒灯", "走道地灯3", "窗下灯带",
               "车库顶灯", "过道壁灯6", "写字台灯", "橱柜线灯", "客厅落地灯", "门廊吊灯1")
TEST_NAMES = ("休息间灯带3", "屏风灯", "中岛吊灯", "门头射灯8")
TRAIN_PARTS = ("过流保护", "电源指示音", "自动关灯", "小夜灯模式", "联网提示灯", "开关音效",
               "断电记忆", "光敏控制", "通电提醒", "电源自检", "开机播报", "待机指示灯")
TEST_PARTS = ("异常告警", "微光模式", "网络状态灯", "断电通知")


def contrasts(*, held):
    names, parts = (TEST_NAMES, TEST_PARTS) if held else (TRAIN_NAMES, TRAIN_PARTS)
    for i, name in enumerate(names):
        for v, op in (("开", "打开"), ("关", "关闭")):
            part, another = parts[i], parts[(i + 1) % len(parts)]
            if held:
                yield "wording", f"现在方不方便把{name}{op}呀", f"想请你{op}{name}，该怎么跟你讲呀"
                yield "wording", f"可否劳烦你{op}{name}呢", f"可否举例说明让你{op}{name}该怎么讲"
                yield "part", f"电源，劳烦给{name}{v}一下", f"{part}，劳烦给{name}{v}一下"
                yield "part", f"能替我{v}下{name}吗", f"能替我{v}下{name}内置的{another}吗"
                yield "extra", f"{op}{name}，亮度留着不变就好", f"{op}{name}，亮度再往上调两格"
                yield "extra", f"窗帘就那样，先帮我{op}{name}", f"窗帘合上，先帮我{op}{name}"
                yield "report", f"请现在{op}{name}呀", f"把“请现在{op}{name}呀”记进会议纪要"
                yield "delay", f"这会儿先帮我{op}{name}一下", f"等开会时才帮我{op}{name}一下"
            else:
                yield "wording", f"麻烦你现在就把{name}{op}行不行", f"想叫你{op}{name}该如何措辞"
                yield "wording", f"{name}，请替我{v}一下行吗", f"{name}，请教我怎样说才能让你把它{v}了"
                yield "wording", f"能不能这就给我{op}{name}呀", f"能不能给我示范一下怎么说才会{op}{name}"
                yield "part", f"电源麻烦替{name}{v}了吧", f"{part}麻烦替{name}{v}了吧"
                yield "part", f"帮我把{name}的供电{op}吧", f"帮我把{name}的{another}{op}吧"
                yield "part", f"电源开关给{name}{v}一下，辛苦", f"{another}给{name}{v}一下，辛苦"
                yield "extra", f"可以把{name}{op}吗，颜色不变", f"可以把{name}{op}吗，颜色也换成暖色"
                yield "extra", f"先不管百叶窗，帮我{op}{name}", f"先把百叶窗打开，再帮我{op}{name}"
                yield "report", f"麻烦{op}{name}行吗", f"写下这句话，麻烦{op}{name}行吗"
                yield "delay", f"现在就替我{v}下{name}好不", f"晚饭后替我{v}下{name}好不"


def samples(reserved):
    """Fail closed on overlap. Keep both sides together and all evaluation fixtures unseen."""
    seen = {normalized(t) for t in reserved}
    groups = []
    for held in (False, True):
        rows = []
        for group, direct, other in contrasts(held=held):
            keys = {normalized(direct), normalized(other)}
            if len(keys) != 2 or not seen.isdisjoint(keys):
                raise ValueError("Duplicate lamp contrast")
            seen.update(keys)
            rows.extend(((group, "uniform", direct), (group, "other", other)))
        groups.append(tuple(rows))
    return tuple(groups)
