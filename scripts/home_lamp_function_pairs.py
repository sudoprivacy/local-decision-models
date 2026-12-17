"""Contrast explicit power controls with functions, before and after a synthetic name."""

_TRAIN_NAMES = ("过厅壁灯", "书柜灯", "衣帽间吸顶灯", "餐边灯带6", "电视墙筒灯", "旋钮床头灯",
                "感应阅读灯", "变色台灯", "走廊声光灯", "智能调光灯")
_TEST_NAMES = ("卧室装饰灯", "小书架灯带4", "落地氛围灯", "楼道夜灯")


def contrasts(*, held=False):
    """Each contrast shares the alias and direction. None is a dispatch rule."""
    names = _TEST_NAMES if held else _TRAIN_NAMES
    features = (("指示音", "自动熄灭", "亮度同步", "智能联控", "定时唤醒", "氛围渐变") if held else
                ("自动色温", "场景联动", "儿童锁", "渐变", "配网提示", "蓝牙广播", "定时提醒", "光感联动",
                 "随音乐变化", "自动调节亮度"))
    for i, name in enumerate(names):
        for verb, long in (("开", "打开"), ("关", "关闭")):
            pairs = (
                ("劳驾把{}的电源先{v}掉", "劳驾把{}的{f}先{v}掉"),
                ("麻烦把{}开关{v}一下", "麻烦把{}{f}{v}一下"),
                ("给{}把电源{v}一下行吗", "给{}把{f}{v}一下行吗"),
                ("{w}{}，不用改亮度", "{w}{}的{f}，不用改亮度"),
                ("只把{}这灯{v}了，不用碰定时", "只把{}的{f}{v}了，不用碰定时"),
                ("{w}{}这盏就行", "{w}{}那个{f}就行"),
                ("电源给我{v}了，{}那盏", "{f}给我{v}了，{}那盏"),
                ("先把开关给{}{v}上吧", "先把{f}给{}{v}上吧"),
                ("{}，我想{v}电源", "{}，我想{v}{f}"),
                ("不用改模式，给我{w}{}", "不用改模式，给我{w}{}的{f}"),
            ) if not held else (
                ("把{}的电源给我{v}下呗", "把{}的{f}给我{v}下呗"),
                ("帮忙把{}开关给{v}了行吗", "帮忙把{}{f}给{v}了行吗"),
                ("先{w}{}，不要调节颜色", "先{w}{}的{f}，不要调节颜色"),
                ("{}这盏先{v}着吧", "{}的{f}先{v}着吧"),
                ("电源帮我给{}{v}一下", "{f}帮我给{}{v}一下"),
                ("把电源{v}掉，就{}这一盏", "把{f}{v}掉，就{}这一盏"),
            )
            for j, pair in enumerate(pairs):
                for kind, template in zip(("power", "feature"), pair, strict=True):
                    text = template.format(name, v=verb, w=long, f=features[(i + j) % len(features)])
                    yield kind, text, name


def supplement(reserved):
    seen = set(reserved)
    train, test = tuple(contrasts()), tuple(contrasts(held=True))
    for kind, text, name in train + test:
        if text in seen or text.count(name) != 1:
            raise ValueError("Non-unique contrast or lamp")
        seen.add(text)
    return train, test
