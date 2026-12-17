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


def scope_pairs(held=False):
    """Independent wording for exclusions, abrupt edits, short groups and attributed speech."""
    names = ("画架灯", "休息区灯带", "灯箱", "铜吊灯") if held else (
        "花架灯", "鱼池灯带", "吧台射灯", "靠门那盏灯", "台阶小灯", "玄关的灯", "灯带", "筒灯",
    )
    for name in names:
        for verb, short in (("打开", "开"), ("关掉", "关")):
            if held:
                single = f"把{name}给{short}了"
                group = f"除了{name}以外全部{short}一下"
                pairs = (
                    (f"就{short}{name}啊", f"转述一下，{group}"),
                    (f"{name}不用管，另外的全{short}喽", f"请你通知保洁{single}"),
                    (f"全都{short}吧，留着{name}", f"他在群里提过要{group}"),
                    (f"刚才我说反了，请{single}", f"室友留的话是{single}"),
                    (f"听好了，{group}", f"老周和我说现在{single}"),
                    (f"你直接{single}行吗", f"他刚叮嘱：{group}"),
                    (f"保安建议过了，我现在请你{single}", f"有人提议{single}"),
                    (f"我的要求是{group}，立即操作", f"把这句话发给他们：{group}"),
                    (f"我刚才说的是要你{single}呀", f"{single}，这是来客说的"),
                    (f"{group}。你现在做就行", f"“{group}”——同事刚才的原话"),
                )
            else:
                single = f"{verb}{name}"
                group = f"除了{name}，其他灯都{short}了"
                pairs = (
                    (f"只{short}{name}", f"主管说要{single}"),
                    (f"{name}都给我{short}上", f"我听他说{single}"),
                    (f"{short}下{name}吧", f"她的消息是{single}"),
                    (f"都{short}了，留一盏{name}别动", f"帮我转告阿姨{group}"),
                    (f"除了{name}统统{short}", f"小张发消息让我{group}"),
                    (f"其余的照明都{short}了，跳过{name}", f"保洁嘱咐要{single}"),
                    (f"只要不是{name}就全{short}了吧", f"他说了，{group}"),
                    (f"{group}，现在就做吧", f"“{single}”，是她说的"),
                    (f"我让你立即{single}", f"转达一下他的话，{single}"),
                    (f"是我说要{single}啊", f"领导要求他们{group}"),
                    (f"小王是说过，但这次是我让你{group}", f"请给大家带句话，{single}"),
                    (f"我改主意了，麻烦{single}", f"{group}，这是同事刚刚转述的"),
                )
            for direct, reported in pairs:
                yield "direct", direct
                yield "relay", reported


def expanded_training(reserved):
    """Check disjointness before extracting any features from the model."""
    excluded = {t for _, t in scope_pairs(held=True)}
    excluded.update(t for _, t in contrasts(held=True))
    excluded.update(reserved)
    rows = training_rows(excluded)
    stream = iter(scope_pairs())
    for direct, reported in zip(stream, stream, strict=True):
        if direct[1] not in excluded and reported[1] not in excluded:
            rows.extend([direct, reported])
    texts = {text for _, text in rows}
    if len(rows) != len(texts) or not texts.isdisjoint(excluded):
        raise ValueError("Unexpected collision in the scope pairs")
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
