"""Paired title substitutions for a frozen 9B purpose evaluation, without field data or dispatch."""

from itertools import product

import numpy as np

_TRAIN = {
    "now": (
        "运行一下{}", "把{}运行起来", "帮我执行{}", "给我开启{}", "马上运行{}", "请启动{}吧",
        "运行一遍{}", "请把{}打开", "开始{}", "立刻执行{}", "来个{}吧",
        "跑一遍{}", "帮忙运行{}", "切换到{}", "现在把{}启动起来",
    ),
    "partial": (
        "运行{}，窗帘别动", "只开{}里的筒灯", "先开{}里面的灯", "启动{}但别动开关",
        "运行{}，我还要再开个灯", "运行{}但只做第一步", "只打开{}里的设备", "启动{}，排除射灯",
        "启动{}的灯带", "把{}的窗帘打开", "按{}运行，只改亮度", "运行{}但是台灯不要关",
    ),
    "version": (
        "运行{}新版", "执行{}2.0", "启用{}第二版", "执行{}备份", "运行{}的草稿", "启动{}复制版",
        "运行原先版本的{}", "运行修改过的{}", "我要{}改版", "运行{}的另一个版本",
    ),
    "other": (
        "我说过要运行{}吗", "我想了解怎么运行{}", "我没让你运行{}", "先不要运行{}",
        "你在执行{}吧", "她说要运行{}", "你是在运行{}吗", "试试运行{}", "请试一下{}",
        "预览一下{}", "测试一下{}", "让我看看{}的内容", "说一下{}", "介绍一下{}",
        "取消运行{}", "别帮我运行{}", "等一会再运行{}", "预约下周运行{}", "等我到了再启动{}",
        "告诉他运行{}", "替我把运行{}翻译一下", "帮我写一句运行{}", "刚才运行{}了吗", "运行{}，算了",
    ),
}

_HELD = {
    "now": (
        "运行{}", "运行{}吧", "来一遍{}", "你来执行{}吧", "麻烦你跑一次{}", "切到{}模式",
        "给我切换成{}", "请把{}跑起来", "现在就把{}开起来", "帮忙开一下{}吧", "就按{}来", "我这就要启动{}",
    ),
    "partial": (
        "运行{}，灯带留着别关", "只把{}里的窗帘拉上", "启动{}但是不许动灯", "把{}的开关关掉",
        "我要{}的射灯亮起来", "执行{}，别碰继电器", "运行{}，还要关筒灯", "只要{}的照明部分",
    ),
    "version": ("运行{}旧版", "打开{}第三版", "运行{}测试版本", "另一个{}帮我打开", "应用{}方案二"),
    "other": (
        "先不运行{}", "运行{}？我在问你", "当时是你在运行{}吧", "刚刚运行{}了吧", "明天傍晚运行{}",
        "让我看看运行{}是什么样", "启动{}是干什么的", "是不是应该运行{}", "运行{}这几个字怎么写",
        "我转述一下，他要运行{}", "她想启动{}", "你能演示一下{}吗", "请先模拟{}吧",
        "下星期一八点启动{}", "刚才我可没让你执行{}",
    ),
}


def make_set(titles, templates):
    rows = [(label, title, pattern.format(title))
            for title, (label, forms) in product(titles, templates.items()) for pattern in forms]
    if (not rows or len(set(text for _, _, text in rows)) != len(rows)
            or any(not title or text.count(title) != 1 or text == title for _, title, text in rows)):
        raise ValueError("Expected one unambiguous title per distinct example")
    return rows


def paired_splits():
    """Hold out both unseen names and unseen ways of phrasing the same request."""
    train = make_set(("晨间开店", "夜间散场", "午休放松", "傍晚迎宾", "周末聚餐", "书房专注"), _TRAIN)
    held = make_set(("清早出门", "夜晚休息", "会客准备"), _HELD)
    keys = (lambda x: x[1], lambda x: x[2], lambda x: x[2].replace(x[1], "{}"), lambda x: x[2].replace(x[1], ""))
    for key in keys:
        if set(map(key, train)) & set(map(key, held)):
            raise ValueError("Training and evaluation overlap")
    return train, held


def _normalize(x, center):
    if x.ndim != 4 or x.shape[1:] != center.shape or x.shape[1:3] != (3, 5) or not np.isfinite(x).all():
        raise ValueError("Expected three complete layers and five views per example")
    centered = x - center
    scale = np.linalg.norm(centered, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale <= 1e-9):
        raise ValueError("Invalid normalized purpose features")
    return (centered / scale).reshape(len(x), 3, -1)


def fit(features, rows, *, remove_title):
    """Train only on a complete crossing of titles and templates.

    Estimate variation between the mean vector of each title and the mean of
    the whole split. With the same phrases under every title, that variation
    need not predict the label. Fold its removal into the linear readout.
    """
    data = np.asarray(features, dtype=np.float32)
    classes = ("now", "version", "partial", "other")
    if not rows or len(rows) != len(data) or {k for k, _, _ in rows} != set(classes):
        raise ValueError("Expected one label per complete training example")
    paired = {}
    index = {}
    for i, (k, title, text) in enumerate(rows):
        if not title or text.count(title) != 1:
            raise ValueError("Invalid title span")
        paired.setdefault(title, set()).add((k, text.replace(title, "{}")))
        index.setdefault(title, []).append(i)
    if len(index) < 2 or len({frozenset(x) for x in paired.values()}) != 1 or any(
        len(paired[name]) != len(index[name]) for name in index
    ):
        raise ValueError("Incomplete or duplicated title substitution")
    center = data.mean(axis=0)
    views = _normalize(data, center)
    targets = np.array([[float(k == x) for x in classes] + [1 if k == "now" else -1] for k, _, _ in rows])
    weights = []
    for level in range(3):
        x = np.ascontiguousarray(views[:, level])
        if remove_title:
            means = np.stack([x[ids].mean(axis=0) for ids in index.values()]).astype(np.float64)
            _, scales, directions = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
            basis = directions[scales > 1e-7]
            x = x - (x @ basis.T) @ basis
        kernel = (x @ x.T).astype(np.float64) / 5
        dual = np.linalg.solve(kernel + np.eye(len(x)) * 0.05, targets)
        weights.append(x.T @ dual / 5)
    weights = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite purpose model")
    return center, weights


def votes(features, model):
    """Return votes from three layers. No control or scheduling effects."""
    center, weights = model
    x = _normalize(np.asarray(features, dtype=np.float32), center)
    if weights.shape != (3, x.shape[2], 5):
        raise ValueError("Incomplete layer weights")
    scores = np.stack([x[:, i, :] @ weights[i] for i in range(3)], axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite purpose scores")
    return (scores[:, :, 0] > scores[:, :, 1:4].max(axis=2)) & (scores[:, :, 4] > 0)


_EXTRA = {
    "now": (
        "启用{}", "进入{}", "开{}", "切入{}", "打开{}", "应用{}", "用{}", "做一下{}",
        "切到{}", "启动下{}", "开一下{}", "开始执行{}", "用一下{}", "直接开{}",
        "立刻开启{}", "开始用{}", "启用{}吧", "开{}吧", "切换{}吧", "打开{}吧", "切到{}吧",
        "应用{}吧", "进入{}吧", "来一回{}", "来个{}", "跑个{}", "开始{}吧",
    ),
    "other": (
        "关闭{}", "不执行{}", "取消{}", "撤销{}", "待会{}", "介绍{}", "预览{}", "演示{}",
        "查{}", "不做{}", "试试{}", "别开{}", "暂停{}", "预约{}", "停用{}",
        "试开{}", "可以{}吗", "停止{}", "要不要{}",
    ),
    "partial": ("开{}里的灯", "只做{}部分", "打开{}灯带", "关闭{}所有灯"),
    "version": ("打开{}B版", "启用{}测试", "应用{}备用版", "启动{}1号"),
}

_FRESH = {
    "now": (
        "启用一下{}", "开启{}吧", "执行{}吧", "使能{}", "开始跑{}", "执行一下{}", "立即运行{}", "请开启{}",
        "劳驾运行{}", "转到{}", "帮我启动{}", "调到{}", "现在开启{}", "运行{}呀", "请应用{}",
        "帮我运行一遍{}",
    ),
    "other": (
        "演示下{}", "停止执行{}", "先别开{}", "稍后跑{}", "搜索{}", "我说启动{}了吗", "聊一下{}",
        "为什么运行{}", "明天下班前启动{}", "刚运行完{}吧", "不启动{}", "放弃{}", "不要启用{}",
        "运行{}没", "试跑{}", "了解{}", "他说执行{}", "怎样开{}", "让他开{}吧", "晚些再开{}吧",
    ),
    "partial": (
        "仅开{}里的射灯", "只动{}的窗帘", "启动{}但灯留着", "运行{}跳过窗帘", "点亮{}内筒灯", "执行{}但只要开灯",
    ),
    "version": ("请开{}2号", "打开{}精简模式", "启用{}副本", "运行{}调试版"),
}


def short_splits():
    old, held = paired_splits()
    fresh = make_set(("夜间安睡", "午后小坐", "晨起洗漱"), _FRESH)
    extra = make_set(tuple(dict.fromkeys(title for _, title, _ in old)), _EXTRA)
    train = old + extra
    if len({r for _, _, r in train}) != len(train):
        raise ValueError("Repeated short training request")
    for key in (lambda x: x[1], lambda x: x[2], lambda x: x[2].replace(x[1], "")):
        groups = [set(map(key, examples)) for examples in (train, held, fresh)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Repeated training or evaluation input")
    return extra, fresh
