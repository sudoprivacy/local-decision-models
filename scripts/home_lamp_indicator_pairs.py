"""Separate a lamp and the small lights or indicators on that lamp in offline training."""

from home_spoken_pause_probe import _identity

NAMES = ("试衣镜灯", "散台吊灯", "午休室台灯", "大堂灯带5", "花架灯", "二楼走道灯", "衣帽架射灯", "工作台灯2")
HELD_NAMES = ("值班室台灯", "长廊灯带4", "橱窗灯", "试验台灯9")
ACCESSORIES = ("指示灯", "通电提示灯", "故障灯", "联网信号灯", "按钮小灯", "小夜灯", "定位灯", "状态灯")
HELD_ACCESSORIES = ("小指示灯", "无线连接灯", "电源故障提示", "睡眠提醒灯")


def examples(held):
    names, features = (HELD_NAMES, HELD_ACCESSORIES) if held else (NAMES, ACCESSORIES)
    templates = (
        ("{name}你给我{v}上吧", "{name}上那个{part}你给我{v}上吧"),
        ("请把{name}这盏{v}了呀", "请把{name}上头的{part}{v}了呀"),
        ("{name}能给我{verb}一下么", "{name}自带的{part}能给我{verb}一下么"),
        ("不要调模式，{verb}{name}就够了", "不要调模式，{verb}{name}的{part}就够了"),
    ) if held else (
        ("给我把{name}这灯{v}了吧", "给我把{name}上边的{part}{v}了吧"),
        ("把{name}给{v}一下行吗", "把{name}那颗{part}给{v}一下行吗"),
        ("{name}此刻就{verb}吧", "{name}上面的{part}此刻就{verb}吧"),
        ("{name}赶紧{verb}一下", "{name}的{part}赶紧{verb}一下"),
        ("{name}先帮忙{v}了", "{name}自带那个{part}先帮忙{v}了"),
        ("灯效保留，{verb}{name}吧", "灯效保留，{verb}{name}上面的{part}吧"),
    )
    for i, name in enumerate(names):
        for v, verb in (("开", "点亮"), ("关", "熄灭")):
            for j, forms in enumerate(templates):
                feature = features[(i + j) % len(features)]
                for role, pattern in zip(("power", "feature"), forms, strict=True):
                    yield role, pattern.format(name=name, part=feature, v=v, verb=verb), name


def split(reserved):
    known = set(map(_identity, reserved))
    fit, evaluate = tuple(examples(False)), tuple(examples(True))
    for _, text, name in fit + evaluate:
        if text.count(name) != 1 or _identity(text) in known:
            raise ValueError("Ambiguous or repeated named-light training example")
        known.add(_identity(text))
    return fit, evaluate
