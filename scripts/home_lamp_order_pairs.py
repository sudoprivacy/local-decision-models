"""Offline object pairs with both verb positions in each training example family."""

from home_spoken_pause_probe import _identity

TRAIN = ("藏书阁吊灯", "备餐区射灯", "化妆间吊灯", "走廊灯带21", "中庭筒灯", "阅读角灯带9", "展架底灯", "鞋柜感应灯")
HELD = ("二楼筒灯", "主厅灯带12", "门廊射灯", "画室落地灯", "卧榻壁灯", "储物间灯条")


def pairs(held):
    """Each block has both object types, with and without the verb in front."""
    if held:
        forms = (("帮忙{v}{n}呗", "麻烦把{n}{v}一下"), ("请你{v}{n}", "能帮我把{n}{v}吗"))
        accessories = ("上头的触摸指示", "的按键提示灯", "上的电量灯")
    else:
        forms = (("{v}{n}", "把{n}{v}"), ("现在就{v}{n}", "现在帮我把{n}{v}吧"))
        accessories = ("的操作键背光", "的联网灯", "的开关指示灯", "面板上的小灯")
    for i, lamp in enumerate(HELD if held else TRAIN):
        for j, versions in enumerate(forms):
            part = accessories[(i + j) % len(accessories)]
            for verb in ("点亮", "熄灭", "打开", "关闭"):
                for fmt in versions:
                    yield "power", fmt.format(n=lamp, v=verb), lamp
                    yield "feature", fmt.format(n=lamp + part, v=verb), lamp


def split(reserved, fixture_names):
    """Exclude names and texts used for fitting or evaluation in earlier captures."""
    known = {_identity(x) for x in fixture_names}
    texts = {_identity(x) for x in reserved}
    for lamp in TRAIN + HELD:
        key = _identity(lamp)
        if not key or key in known:
            raise ValueError("Fixture names must be disjoint")
        known.add(key)
    training, test = tuple(pairs(False)), tuple(pairs(True))
    for _, text, lamp in training + test:
        key = _identity(text)
        if not key or text.count(lamp) != 1 or key in texts:
            raise ValueError("Repeated or ambiguous utterance")
        texts.add(key)
    return training, test
