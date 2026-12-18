"""Offline object-order contrasts for a named light and its ancillary circuitry."""

from home_spoken_pause_probe import _identity

TRAIN_NAMES = ("露营灯3", "厨房壁灯", "玄关小灯", "舞台照明灯", "车棚吊灯", "衣柜灯带4", "更衣室筒灯", "桌面射灯")
HELD_NAMES = ("门边灯9", "休闲区吊灯", "展柜射灯", "过厅灯带6")
TRAIN_FEATURES = ("通电提示", "电源保护", "电源状态显示", "电源告警", "开关提示灯", "电源保护开关", "上电提醒", "电源自检")
HELD_FEATURES = ("通电播报", "电源过热保护", "电源故障提示", "通电状态指示")


def variants(held):
    names, features = (HELD_NAMES, HELD_FEATURES) if held else (TRAIN_NAMES, TRAIN_FEATURES)
    pairs = (
        ("{obj}，给{name}{v}下好吗", "{name}的{obj}给我{v}下好吗"),
        ("{obj}请给{name}{v}了嘛", "把{name}的{obj}给{v}了嘛"),
        ("帮我{w}{obj}吧，说的是{name}", "帮我{w}{name}的{obj}吧"),
    ) if held else (
        ("{obj}给{name}先{v}了吧", "先把{name}的{obj}{v}了吧"),
        ("{obj}帮我给{name}{v}一下", "把{name}的{obj}帮我{v}一下"),
        ("麻烦{w}{obj}，是{name}那盏", "麻烦{w}{name}那盏的{obj}"),
        ("{obj}给{name}{v}了行吗", "{name}的{obj}{v}了行吗"),
    )
    for idx, name in enumerate(names):
        for verb, full in (("开", "打开"), ("关", "关闭")):
            for j, forms in enumerate(pairs):
                feature = features[(idx + j) % len(features)]
                power = ("电源", "电源开关", "开关")[(idx + j) % 3]
                for pattern in forms:
                    for label, obj in (("power", power), ("feature", feature)):
                        yield label, pattern.format(name=name, obj=obj, v=verb, w=full), name


def split(reserved):
    train, held = tuple(variants(False)), tuple(variants(True))
    seen = {_identity(text) for text in reserved}
    for _, text, name in train + held:
        key = _identity(text)
        if text.count(name) != 1 or key in seen:
            raise ValueError("Ambiguous target or repeated object-order example")
        seen.add(key)
    return train, held
