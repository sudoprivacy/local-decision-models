"""Offline speech attribution on the frozen purpose pass, without device access."""
from home_power_purpose_probe import normalized


def contrasts(held=False):
    """Pair identical operations with direct instructions and mentions by a third party."""
    names = ("镜子边的灯", "床尾灯", "这一排照明", "二楼的灯带") if held else (
        "墙上的壁灯", "餐桌吊灯", "酒柜灯带", "落地灯", "书架上的灯", "卫生间主灯", "客厅所有灯", "楼梯射灯",
    )
    if held:
        direct = (
            "那就{}吧", "我叫你{}啊", "能请你{}么", "听我指挥，马上{}",
            "我说{}，就现在", "老李提的我同意，你这就{}",
            "麻烦照办，{}", "不用等师傅了，现在{}",
            "前台刚说不必管，但我现在请你{}", "请你按要求做好这件事，{}",
        )
        reported = (
            "他讲现在{}", "主管的原话是{}", "那位女士刚吩咐过{}",
            "姐姐在电话里说，{}", "同事发来的是「{}」", "转告保安要{}",
            "“{}”是隔壁同事刚说的话", "有人在群里写了{}", "她当时说的是{}", "消息内容为：{}",
        )
    else:
        direct = (
            "{}", "请{}", "快点{}呗", "我想让你现在{}", "你能不能{}呢",
            "我说的就是{}，请照做", "我说{}，现在执行", "这次我要求你{}",
            "刚刚有人建议过了，我现在明确要求你{}", "他们的方案我批准，你来{}吧",
            "不用管小李，你给我{}", "我替大家决定了，马上{}",
        )
        reported = (
            "他说要{}", "小明刚说{}", "物业群里说要{}", "我朋友说立刻{}",
            "她说过，{}", "别人让我{}", "妈妈说的是“{}”", "聊天记录里写着：{}",
            "“{}”是他刚才说的", "{}，这是别人发给我的原话", "麻烦告诉前台{}", "请提醒楼上{}",
        )
    for name in names:
        for verb in ("打开", "关闭"):
            for label, templates in (("direct", direct), ("relay", reported)):
                for phrase in templates:
                    yield label, phrase.format(verb + name)


def training_rows(reserved):
    excluded = {text for _, text in contrasts(held=True)}
    excluded.update(reserved)
    rows = list(contrasts())
    texts = {text for _, text in rows}
    if len(texts) != len(rows) or not texts.isdisjoint(excluded):
        raise ValueError("Training and evaluation utterances must be disjoint")
    return rows


def fit(features, labels):
    """One independent ridge readout per view. Positive values indicate quoted speech."""
    import numpy as np

    data = np.asarray(features, dtype=np.float64)
    if (data.ndim != 3 or data.shape[:2] != (len(labels), 3) or not np.isfinite(data).all()
            or set(labels) != {"direct", "relay"} or labels.count("direct") != labels.count("relay")):
        raise ValueError("Expected a balanced speech contrast with three views")
    y = np.array([1.0 if label == "relay" else -1.0 for label in labels])
    fitted = []
    for raw in data.transpose(1, 0, 2):
        center = raw.mean(axis=0)
        x = normalized(raw, center)
        weight = x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(y)), y)
        fitted.append((center, weight))
    return tuple(fitted)


def margins(features, readouts):
    import numpy as np

    if len(readouts) != 3 or len(features) != 3:
        raise ValueError("Missing purpose or utterance view")
    values = [float(normalized(row, center) @ weight)
              for row, (center, weight) in zip(features, readouts, strict=True)]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite attribution score")
    return values


def flags_reported(values):
    """Compare three independent views offline. A negative result never authorizes execution."""
    from math import isfinite

    if len(values) != 3 or not all(isfinite(value) for value in values):
        raise ValueError("Expected three finite speaker margins")
    return sum(value > 0 for value in values) >= 2
