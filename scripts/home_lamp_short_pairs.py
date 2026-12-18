"""Offline-only contrasts between operating a fixture and its status light."""

from home_spoken_pause_probe import _identity

TRAIN = ("柜底灯条5", "楼道筒灯", "画架灯", "大厅射灯", "书柜灯带8", "阁楼顶灯", "水吧吊灯", "化妆台灯")
HELD = ("衣柜顶灯", "展窗灯带6", "茶室筒灯", "餐厅射灯")


def examples(held):
    """Pair each power request with one change of object, keeping the verb fixed."""
    if held:
        names = HELD
        forms = ("给我把{}{}", "麻烦把{}{}吧", "{}现在就{}")
        features = ("的联网指示灯", "上面的触控灯", "的充电指示灯")
    else:
        names = TRAIN
        forms = ("把{}{}", "帮我把{}{}", "{}给我{}", "请把{}{}")
        features = ("的电源指示灯", "的按键背光", "上的小指示灯", "的状态灯")
    for i, lamp in enumerate(names):
        for j, fmt in enumerate(forms):
            part = features[(i + j) % len(features)]
            for verb in ("点亮", "熄灭", "打开", "关闭"):
                yield "power", fmt.format(lamp, verb), lamp
                yield "feature", fmt.format(lamp + part, verb), lamp


def split(reserved, existing_names):
    """Do not borrow previously observed fixtures, utterances or their near-duplicates."""
    names = {_identity(n) for n in existing_names}
    for name in TRAIN + HELD:
        key = _identity(name)
        if not key or key in names:
            raise ValueError("Repeated fixture")
        names.add(key)
    seen = {_identity(raw) for raw in reserved}
    train, held = tuple(examples(False)), tuple(examples(True))
    for _, raw, name in train + held:
        key = _identity(raw)
        if not key or key in seen or raw.count(name) != 1:
            raise ValueError("Repeated or ambiguous request")
        seen.add(key)
    return train, held
