"""Synthetic short requests that contrast lamp power with a prefixed feature."""

from home_spoken_pause_probe import _identity

TRAIN_NAMES = ("木架灯", "接待台灯", "楼道夜灯", "梳妆镜灯", "走道灯带6", "玄关吊灯", "露台壁灯", "前厅轨道灯")
TEST_NAMES = ("茶水间灯", "衣架灯", "画廊射灯7", "吧台灯带4")
TRAIN_NOUNS = ("电源灯", "开关声", "电源检测器", "过载保护", "电源提示音", "断电记忆", "开关反馈音", "节能保护")
TEST_NOUNS = ("电源异常报警", "电压保护", "通电提示", "开关指示灯")


def examples(held):
    names, nouns = (TEST_NAMES, TEST_NOUNS) if held else (TRAIN_NAMES, TRAIN_NOUNS)
    forms = (
        "{obj}给{name}{verb}下呗", "{obj}帮我给{name}{long}吧",
        "{obj}给{name}先{verb}了", "{obj}啊，给{name}{verb}掉",
    ) if held else (
        "{obj}给{name}{verb}了", "{obj}给{name}{long}",
        "{obj}给{name}{verb}一下呀", "{obj}给{name}{verb}掉吧",
    )
    for i, name in enumerate(names):
        for short, long in (("开", "打开"), ("关", "关闭")):
            for j, form in enumerate(forms):
                power = ("电源", "电源开关", "总电源", "开关")[(i + j) % 4]
                other = nouns[(i + j) % len(nouns)]
                for kind, obj in (("power", power), ("feature", other)):
                    yield kind, form.format(obj=obj, name=name, verb=short, long=long), name


def split(reserved):
    seen = {_identity(text) for text in reserved}
    train, test = tuple(examples(False)), tuple(examples(True))
    for _, text, name in train + test:
        key = _identity(text)
        if key in seen or text.count(name) != 1:
            raise ValueError("Duplicate request or invalid lamp name")
        seen.add(key)
    return train, test
