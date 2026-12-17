"""Synthetic task-object contrasts and a joint readout for a frozen purpose pass."""


def examples(held):
    names = ("迎宾灯", "定时廊灯", "门厅语音灯", "楼梯感应灯带") if held else (
        "儿童房台灯", "沙发灯", "床头感应灯", "蓝牙吸顶灯", "闹铃床头灯", "护眼阅读灯",
        "床边触摸灯", "走道夜灯", "自动壁灯", "厨房射灯组1",
    )
    nouns = ("时钟", "光线检测", "开机音效", "远程遥控", "动态效果", "节能定时", "唤醒铃声", "灯光同步") if held else (
        "手势操作", "提示铃", "节奏同步", "睡眠提醒", "感应控制", "背景音", "闹铃", "日出模拟", "节能保护", "播放器",
    )
    patterns = (
        ("顺手把{}给{v}了好不", "顺手把{}的{f}给{v}了好不"),
        ("{}能帮我{v}了嘛", "{}的{f}能帮我{v}了嘛"),
        ("给{}这灯{v}一下吧", "给{}的{f}{v}一下吧"),
        ("电源现在给{}{v}下", "{f}现在给{}{v}下"),
        ("开关给{}{v}了行不行", "{f}给{}{v}了行不行"),
        ("给我把电源{v}了，就{}", "给我把{f}{v}了，就{}"),
        ("不要调亮度，先{w}{}", "不要调亮度，先{w}{}的{f}"),
        ("{w}{}就可以了", "{w}{}里的{f}就可以了"),
    ) if held else (
        ("请把{}这盏给{v}了好吗", "请把{}的{f}给{v}了好吗"),
        ("麻烦你把{}{v}下啊", "麻烦你把{}的{f}{v}下啊"),
        ("帮我给{}{v}一下灯", "帮我给{}{v}一下{f}"),
        ("电源先给{}{v}了吧", "{f}先给{}{v}了吧"),
        ("麻烦把电源给{}{v}掉", "麻烦把{f}给{}{v}掉"),
        ("请{w}电源，指的是{}", "请{w}{f}，指的是{}"),
        ("{}灯光帮我{v}下", "{}那个{f}帮我{v}下"),
        ("直接{w}{}吧，模式不用切", "直接{w}{}的{f}吧，模式不用切"),
    )
    for k, name in enumerate(names):
        for verb, long in (("开", "打开"), ("关", "关闭")):
            for j, templates in enumerate(patterns):
                f = nouns[(j + k) % len(nouns)]
                for kind, template in zip(("power", "feature"), templates, strict=True):
                    yield kind, template.format(name, f=f, v=verb, w=long), name


def split(reserved):
    used = set(reserved)
    training, evaluation = tuple(examples(False)), tuple(examples(True))
    for _, text, name in training + evaluation:
        if text in used or text.count(name) != 1:
            raise ValueError("An object contrast overlaps another sample")
        used.add(text)
    return training, evaluation


def fit_joint(x, labels):
    """One ridge regression on the normalized views with their averaged Gram matrix."""
    import numpy as np
    from home_power_purpose_probe import normalized

    x = np.asarray(x, dtype=np.float64)
    if (x.ndim != 3 or x.shape[:2] != (len(labels), 3) or not np.isfinite(x).all()
            or set(labels) != {"power", "feature"} or labels.count("power") != labels.count("feature")):
        raise ValueError("Expected three finite views per balanced example")
    centers = x.mean(axis=0)
    views = [normalized(x[:, i], c) for i, c in enumerate(centers)]
    gram = sum(view @ view.T for view in views) / len(views)
    y = np.array([1.0 if label == "feature" else -1.0 for label in labels])
    coefficients = np.linalg.solve(gram + 0.1 * np.eye(len(x)), y)
    return [(center, view.T @ coefficients) for center, view in zip(centers, views, strict=True)]


def functional(values):
    import math

    if len(values) != 3 or not all(map(math.isfinite, values)):
        raise ValueError("Expected three finite components")
    return math.fsum(values) > 0
