"""Contrast an immediate instruction with a status check, narration or trial."""

import numpy as np


def fit_discussion(features, labels):
    """Only a veto. Inputs come from the unmodified first scene-intent pass."""
    data = np.asarray(features, dtype=np.float32)
    if (data.ndim != 4 or data.shape[1:3] != (3, 5) or not data.shape[-1]
            or not np.isfinite(data).all() or len(data) != len(labels) or set(labels) != {"directive", "discussion"}):
        raise ValueError("Invalid discussion training split")
    center = data.mean(axis=0)
    view = data - center
    scale = np.linalg.norm(view, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale <= 1e-9):
        raise ValueError("Degenerate discussion features")
    view /= scale
    y = np.array([1.0 if label == "discussion" else -1.0 for label in labels])
    weights = []
    for i in range(3):
        x = np.ascontiguousarray(view[:, i].reshape(len(data), -1))
        kernel = (x @ x.T).astype(np.float64) / 5
        weights.append(x.T @ np.linalg.solve(kernel + np.eye(len(data)) * 0.05, y) / 5)
    weights = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid discussion model")
    return center, weights


def contrast_rows():
    """Generate matched titles with a balance of everyday short and long forms."""
    commands = (
        "运行{}", "启动{}", "执行{}", "开启{}", "运行{}吧", "执行{}吧", "打开{}模式",
        "运行一下{}", "启动一下{}", "切换到{}模式", "来一遍{}", "请打开{}", "帮忙启动{}",
        "给我运行{}", "来个{}", "下边执行{}", "现在运行{}吧", "直接执行{}就行", "现在就运行{}",
        "请您运行{}这个场景", "帮我执行一次{}场景", "把{}开一下吧", "我想运行{}，现在就做",
        "请你马上运行{}", "你运行{}吧", "你执行{}吧", "你帮我运行{}吧", "请你运行{}吧",
        "这会儿请切到{}", "请把{}启动起来", "麻烦你执行一下{}", "现在开始跑{}",
        "你现在帮我开{}", "跑一遍{}呗", "马上给我开{}模式", "运行{}，谢谢",
        "请立即给我启动{}", "劳驾，帮我跑一下{}", "按平时的方案运行{}", "现在开始{}",
    )
    discussion = (
        "你在执行{}吧", "你正在启动{}吧", "你是在运行{}吧？", "它在执行{}吧", "你刚才运行{}吧",
        "已经运行{}了吧", "刚刚运行{}了吧", "你现在在运行{}吗", "刚执行{}吧", "不是刚启动了{}吗",
        "你是不是已经启动{}", "刚刚执行过{}没有", "你在执行{}对不对", "刚才在跑{}吧",
        "我猜正在运行{}", "刚才执行{}成功了吧", "你在跑{}吧", "你之前运行过{}吧",
        "刚才有人在执行{}", "你运行过{}吧", "你运行{}了没有", "他们在运行{}吧",
        "你正在运行{}对吗", "我想知道你在执行{}吗", "你确定刚才运行了{}吗",
        "试试{}吧", "测试一下{}", "先试一下{}", "试一下{}吧", "试试运行{}",
        "演示一下{}给我看", "我想预演一下{}", "模拟启动{}", "做一下{}的测试", "试一试{}",
        "她想看你执行{}", "他应该已经运行{}了", "说一句执行{}吧", "把运行{}写下来", "我说过启动{}吗",
    )
    for title in ("小厅观影", "午间会客", "傍晚散会", "店铺开门", "露台就餐", "午后迎宾"):
        for label, forms in (("directive", commands), ("discussion", discussion)):
            for form in forms:
                yield label, title, form.format(title)


def fresh_contrasts():
    """Separate titles and templates. Reuse no command or status form from training."""
    direct = (
        "你现在就运行{}吧", "直接给我执行{}", "你先启动{}吧", "帮我开下{}模式",
        "请立即运行{}", "帮我跑一遍{}", "现在按平时设置启动{}", "直接按原样跑{}",
        "请你执行{}吧", "切成{}模式", "现在开始执行{}", "麻烦运行{}吧",
    )
    discuss = (
        "我猜你还在运行{}吧", "刚才刚开了{}吧", "你还在运行{}吗", "这会儿在执行{}吧",
        "你是在执行{}么", "是不是在运行{}", "你刚运行了{}对不对", "你刚才运行{}了对吗",
        "你在运行{}是吗", "你有执行过{}吗", "咱们刚执行{}了吧", "你在启动{}吗",
        "先预览一下{}吧", "{}可以试演一下吗", "我想先试一试{}", "把{}试一下",
        "你能不能先模拟运行{}", "尝试一下{}看看", "我问你有没有运行{}", "查查是不是已经在跑{}了",
    )
    for title in ("新店迎宾", "晚宴散场", "书房小休"):
        for label, forms in (("new_directive", direct), ("new_discussion", discuss)):
            for form in forms:
                yield label, title, form.format(title)
