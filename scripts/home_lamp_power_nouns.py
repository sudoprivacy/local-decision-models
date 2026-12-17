"""Offline minimal pairs for power, a power switch and similarly named features."""

from home_spoken_pause_probe import _identity

NAMES = ("衣帽间灯", "浴室镜灯", "门外壁灯", "办公吊灯", "洗墙灯", "柜内灯", "前台顶灯", "地脚灯")
FEATURES = ("电源提示", "电源记忆", "电源指示灯", "电源管理", "开关延时", "电源监控", "开关音效", "电源联动")
HOLDOUT_NAMES = ("储物间灯", "床脚灯", "茶几灯带", "书柜灯")
HOLDOUT_FEATURES = ("电源故障提醒", "开关反馈", "电源状态灯", "电源检测")


def variants(held):
    names, features = (HOLDOUT_NAMES, HOLDOUT_FEATURES) if held else (NAMES, FEATURES)
    forms = (
        "麻烦把{obj}给{name}{v}了呀", "{obj}这会儿给{name}{v}一下",
        "{name}那盏的{obj}帮忙{v}下呗", "请直接{w}{name}的{obj}吧",
    ) if held else (
        "帮忙把{obj}给{name}{v}一下吧", "把{obj}先给{name}{v}了",
        "请给{name}把{obj}{v}了", "现在帮我{w}{name}的{obj}",
    )
    for i, name in enumerate(names):
        for v, w in (("开", "打开"), ("关", "关闭")):
            for j, pattern in enumerate(forms):
                power = ("电源", "电源开关", "开关")[(i + j) % 3]
                feature = features[(i + j) % len(features)]
                for label, obj in (("power", power), ("feature", feature)):
                    yield label, pattern.format(obj=obj, name=name, v=v, w=w), name


def split(reserved):
    seen = {_identity(x) for x in reserved}
    train, test = tuple(variants(False)), tuple(variants(True))
    for _, text, name in train + test:
        normalized = _identity(text)
        if normalized in seen or text.count(name) != 1:
            raise ValueError("Repeated text or ambiguous target in power pairs")
        seen.add(normalized)
    return train, test
