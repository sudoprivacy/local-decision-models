"""Offline auxiliary classification on the resident purpose prompt's frozen last token.

The auxiliary output is not a device selection, a target set or an authorization.
"""
from collections import Counter

LABELS = ("on", "off", "hold", "other")


def lessons():
    # Alternate whole-room, exceptions and single-target requests. A negative
    # surface form alone cannot distinguish a veto from a local exclusion.
    names = ("落地阅读灯", "橱柜射灯", "床边小夜灯", "起居室壁灯", "餐桌吊灯", "门口的灯",
             "画室灯带", "楼梯地灯", "阳台筒灯", "洗手池镜灯", "台面灯", "玄关主灯")
    for i, name in enumerate(names):
        another = names[(i + 5) % len(names)]
        scope = ("所有灯", "全部的灯带", "客厅的灯", "屋里所有照明", "左边的几盏灯", "房间里的壁灯",
                 "这儿的射灯", "走廊上所有的灯", "两边的吊灯", "院子里的灯", "一楼所有灯具", "全部光源")[i]
        for label, verb, short, other in (("on", "打开", "开", "关"), ("off", "关掉", "关", "开")):
            group = (f"{name}不动，把剩下的灯都{verb}", f"只保留{name}，其余全部{short}掉",
                     f"给我{verb}除{name}以外的照明", f"把灯全{short}了，唯独{name}不要动")[i % 4]
            for text in (f"{verb}{name}", f"劳驾把{name}给我{short}一下吧", f"{scope}全部{short}上",
                         f"我想让你把{scope}全{verb}", group, f"别动{another}，单独{verb}{name}就行",
                         f"能不能帮我把{name}和{another}都{verb}呀", f"{scope}给我{short}一下",
                         f"先不用动……不，我改主意了，立即{group}", f"{scope}都{short}了，色温别改",
                         f"不要{other}，是让你{short}一下{name}", f"麻烦{group}，别碰窗帘"):
                yield label, text
            for text in (f"{scope}都不要{short}", f"现在别{verb}{name}", f"{scope}一盏也别给我{short}",
                         f"不用{verb}{scope}", f"请勿{verb}{name}和{another}", f"先别{short}{scope}，我再想想",
                         f"我可没说要{group}，先什么都别动", f"取消刚才的指令：{group}",
                         f"{group}……算了，就保持这样", f"我不想你{group}，维持现状就好",
                         f"不准动灯，先别{group}", f"我说的是不要{group}，灯就保持原样"):
                yield "hold", text
            for text in (f"如何{verb}{name}？", f"他说想{group}，我怎么回复比较好？",
                         f"介绍一下{group}的做法", f"帮忙翻译「{group}」", f"过十分钟再{verb}{scope}",
                         f"帮我设置每天晚上七点{group}", f"查询一下{name}是不是{short}着",
                         f"{name}调亮一些然后再{verb}{another}", f"{name}的亮度调成百分之七十",
                         f"把{name}{short}了，{another}则{other}一下"):
                yield "other", text


def withheld():
    for lamp in ("水吧灯", "化妆镜前的灯", "鱼缸照明", "茶几上方那盏"):
        for label, verb, short in (("on", "点亮", "开"), ("off", "熄灭", "关")):
            cmd = f"{lamp}除外，全屋的灯统统{verb}"
            for text in (cmd, f"那就{short}一下{lamp}呗", f"可以替我{verb}{lamp}么",
                         f"只要别去管{lamp}，余下都{short}吧", f"不用再等，马上{cmd}"):
                yield label, text
            for text in (f"不必去{verb}{lamp}", f"{lamp}暂时可别{short}了呀", f"算了，不必{cmd}，一切照旧",
                         f"千万别照这个做：{cmd}", f"{cmd}，当我没说，留着原样"):
                yield "hold", text
            for text in (f"我要如何让系统帮我{verb}{lamp}", f"你能教教我{cmd}的操作步骤吗",
                         f"语法检查：{cmd}", f"预约下礼拜五{cmd}", f"我想查一下{lamp}有没有被{verb}过"):
                yield "other", text


def unique(rows):
    out = {}
    for label, text in rows:
        if label not in LABELS or not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid labeled instruction")
        if out.setdefault(text, label) != label:
            raise ValueError("Conflicting labeled instruction")
    return [(label, text) for text, label in out.items()]


def partition(held):
    excluded = {text for _, _, text in held}
    train = [(label, text) for label, text in unique(lessons()) if text not in excluded]
    counts = Counter(label for label, _ in train)
    if len(counts) != len(LABELS) or min(counts.values()) < 100:
        raise ValueError("Insufficient disjoint examples")
    return train


def fit(features, labels, ridge):
    """Balanced kernel ridge, fitted only on the synthetic training rows."""
    import numpy as np

    x = np.asarray(features, dtype=np.float64)
    if (x.ndim != 2 or x.shape[0] != len(labels) or set(labels) != set(LABELS) or not np.isfinite(x).all()
            or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid inputs for frozen feature readout")
    center = x.mean(axis=0)
    x = normalized(x, center)
    y = np.eye(len(LABELS))[[LABELS.index(v) for v in labels]]
    weights = (y.sum(axis=0) * len(LABELS) / len(labels))[y.argmax(axis=1)]
    a = np.linalg.solve(x @ x.T + ridge * np.diag(weights), y)
    return center, x.T @ a


def normalized(x, center):
    import numpy as np

    delta = np.asarray(x, dtype=np.float64) - center
    norms = np.linalg.norm(delta, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-9):
        raise ValueError("Invalid hidden states")
    return delta / norms


def classify(rows, readout):
    import numpy as np

    center, weights = readout
    scores = normalized(rows, center) @ weights
    if scores.ndim != 2 or scores.shape[1] != len(LABELS) or not np.isfinite(scores).all():
        raise ValueError("Invalid auxiliary output")
    result = []
    for row in scores:
        top, second = np.argsort(-row)[:2]
        gap = float(row[top] - row[second])
        result.append((LABELS[top] if gap > 0 else None, gap))
    return result
