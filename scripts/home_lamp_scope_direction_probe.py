"""Synthetic, disjoint comparisons of explicit power direction and membership intent.

Does not predict lamp identities, grant permissions, or send commands. An
"only" request can name more than one lamp. Hold includes non-power and
mixed requests that a uniform-direction operation must not implement.
"""
from unicodedata import normalize


def identity(text):
    return "".join(c for c in normalize("NFKC", text).casefold() if c.isalnum())


def lessons():
    fixtures = ("厨房吊灯", "鞋柜灯", "小夜灯", "门廊灯", "茶桌上面的灯", "卧室灯组2",
                "过道壁灯", "电视柜下边那条灯带", "阳台顶灯", "玄关灯1")
    for i, lamp in enumerate(fixtures):
        other = fixtures[(i + 1) % len(fixtures)]
        for direction, verb, op in (("on", "开", "打开"), ("off", "关", "关掉")):
            action = f"{op}{lamp}"
            for t in (f"请{action}", f"只{verb}{lamp}", f"请{verb}一下{lamp}，别的别碰",
                      f"不用调亮度，{action}", f"先别动{other}，麻烦你{action}",
                      f"{other}不用动，我只要你把{lamp}{verb}了", f"保持其余灯不变，{action}",
                      f"现在就把{lamp}{verb}一下", f"{verb}{lamp}跟{other}这两个",
                      f"能单独帮忙{action}吗", f"不要顺手调整别的，只把{lamp}{verb}上",
                      f"就把{lamp}给我{verb}了，别顺带去动其他东西",
                      f"不必再等了，{action}吧", f"{action}，但不要改{other}"):
                yield "only", direction, t
            for t in (f"所有灯都{verb}一下，{lamp}也算", f"连同{lamp}的灯全给我{verb}掉",
                      f"这屋包括{lamp}在内统一{verb}灯", f"{lamp}也一起{verb}，其他灯也一样",
                      f"我要{verb}这间屋子的每盏灯，包含{lamp}", f"{lamp}在内的全部照明都{verb}上"):
                yield "all", direction, t
            for t in (f"别去动{lamp}，其余都{verb}掉", f"把{lamp}排除掉，{op}别的灯",
                      f"给我{verb}除了{lamp}之外的全部灯", f"除了{lamp}全{verb}",
                      f"{lamp}留着，剩下的都给我{verb}上", f"全屋{verb}灯，但保留{lamp}原状",
                      f"不用碰{lamp}和{other}，其他的全{verb}", f"只留下{lamp}，其他灯都{verb}掉"):
                yield "except", direction, t
            for t in (f"先别{action}", f"不用帮忙{action}了", f"不要{verb}{lamp}，其他的也不要动",
                      f"我没要求你{action}", f"{action}，哎等会，取消吧",
                      f"他让你{action}，我只是转达", f"如果我要{action}呢", f"下周一{action}",
                      f"翻译这段话：{action}", f"怎么才能{action}", f"{lamp}现在是{verb}着吗",
                      f"不要只{verb}{lamp}", f"给我说明一下只{verb}{lamp}的办法",
                      f"请保持原状，{lamp}不用{verb}", f"除了{lamp}都{verb}这种说法对不对",
                      f"让{lamp}{verb}的事情先不办了", f"他说替我{action}就好",
                      f"{action}和调节窗帘一起做", f"通知他去{action}，不用你动设备",
                      f"{action}就行只是举个例子"):
                yield "hold", "hold", t
        for t in (f"{lamp}开，{other}关", f"把{lamp}关了，{other}打开", f"{lamp}稍微亮点就行",
                  f"把{lamp}的色温调到三千", f"把{lamp}开到六成，别去管{other}"):
            yield "hold", "hold", t
    for verb, direction in (("打开", "on"), ("关闭", "off")):
        for t in ("{}全部灯", "{}房内所有灯", "全屋照明请全部{}", "所有的灯麻烦你帮我{}一下",
                  "每一盏都给我{}", "这里的灯一个都别落下，全部{}"):
            yield "all", direction, t.format(verb)


def withheld():
    fixtures = ("水吧照明", "床脚灯3", "浴室镜灯", "角落那盏落地灯")
    for i, lamp in enumerate(fixtures):
        other = fixtures[(i + 1) % len(fixtures)]
        for direction, verb, op in (("on", "开", "点亮"), ("off", "关", "熄灭")):
            for t in (f"就{op}{lamp}，旁边那几盏照常", f"{lamp}替我{verb}下，剩下的不用你动",
                      f"只要{lamp}能{verb}就成", f"先让其他照旧，把{lamp}给{verb}了吧",
                      f"别顺便改颜色，{op}{lamp}", f"想让你单{verb}一个{lamp}",
                      f"其他开关不要碰，{lamp}和{other}给我{op}", f"你能为我{op}{lamp}吗"):
                yield "only", direction, t
            for t in (f"{lamp}一并{op}，一盏别漏", f"麻烦整间照明都{verb}上，当然也包括{lamp}",
                      f"别漏了{lamp}，把灯通通{op}"):
                yield "all", direction, t
            for t in (f"{lamp}的状态请保留，把另外的灯{verb}一下", f"除去{lamp}之外，通通{op}",
                      f"这里的灯我想都{verb}了，唯独{lamp}不要", f"{lamp}放着不管，别的全{verb}"):
                yield "except", direction, t
            for t in (f"明天早晨帮我{op}{lamp}", f"把{lamp}{verb}了，啊不，算了",
                      f"不必替我{op}{lamp}", f"朋友说他会{verb}{lamp}的", f"别{verb}任何灯，{lamp}也不要",
                      f"示范一句关于{op}{lamp}的说法", f"想知道能否只{op}{lamp}，并没有让你操作",
                      f"不要把{lamp}给{verb}上，其他照常", f"只{verb}{lamp}是什么意思",
                      f"把{lamp}的开关位置发我，等会我自己{verb}", f"她想{op}{lamp}，我不想"):
                yield "hold", "hold", t
        for t in (f"{lamp}亮一点，别动开关", f"想要{lamp}和{other}一个点亮一个熄灭",
                  f"{lamp}色温稍暖些", f"{lamp}打开后顺手拉窗帘"):
            yield "hold", "hold", t


def partition(reserved):
    train = list(lessons())
    held = list(withheld())
    keys = {identity(t) for _, _, t in train}
    test = {identity(t) for _, _, t in held}
    if (len(keys) != len(train) or len(test) != len(held)
            or keys & test or (keys | test) & {identity(t) for t in reserved}):
        raise ValueError("Overlapping scope tasks")
    return train, held


def fit(values, labels, ridge=0.1):
    """A balanced linear readout of each frozen 9B representation."""
    import numpy as np

    x = np.asarray(values, dtype=np.float64)
    if (x.ndim != 2 or len(x) != len(labels) or len(set(labels)) < 2
            or not np.isfinite(x).all() or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid scope training data")
    classes = sorted(set(labels))
    center = x.mean(axis=0)
    x = normalize_rows(x, center)
    y = np.eye(len(classes))[[classes.index(label) for label in labels]]
    weight = y.sum(axis=0)[y.argmax(axis=1)] * len(classes) / len(x)
    dual = np.linalg.solve(x @ x.T + ridge * np.diag(weight), y)
    return center, x.T @ dual, classes


def normalize_rows(x, center):
    import numpy as np

    delta = x - center
    norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm <= 1e-9):
        raise ValueError("Invalid scope features")
    return delta / norm


def vote(features, projections):
    """Keep disagreement separate from an explicit hold or power direction."""
    import numpy as np

    if len(features) != 3 or len(projections) != 3:
        raise ValueError("Three views required")
    results = []
    for row, (center, weights, classes) in zip(features, projections, strict=True):
        scores = normalize_rows(row, center) @ weights
        if scores.shape != (len(classes),) or not np.isfinite(scores).all():
            raise ValueError("Invalid scope scores")
        winners = np.flatnonzero(scores == scores.max())
        results.append(classes[int(winners.item())] if len(winners) == 1 else None)
    return next((k for k in results if k is not None and results.count(k) >= 2), "unknown")
