"""Synthetic title selection examples for an offline comparison with the frozen 9B.

No labels or transformed utterances are passed to the scorer. Training has
different titles from both the regression packs and the unseen challenge.
"""

TRAIN = ("大厅收工", "贵宾到场", "晨会准备", "庭院观星", "前厅迎客", "二楼午眠")
CHALLENGE = ("临时休息", "闭馆离店", "晚间聚餐")
POSITIVE = (
    "启动{}", "执行{}", "开启{}吧", "运行{}", "运行{}吧", "现在运行{}呀",
    "跑一下{}", "帮忙运行{}吧", "立刻执行{}", "请运行{}", "切换到{}模式",
    "现在就打开{}场景", "请启动{}模式", "直接运行{}", "给我来一次{}", "这就开始{}",
)
NEGATIVE = {
    "stop": ("不要运行{}", "别运行{}吧", "停下{}", "不用再打开{}", "关闭{}", "取消启动{}",
             "别执行{}", "等等再开{}", "暂停{}吧", "关掉{}", "请不要运行{}了", "停止运行{}"),
    "ask": ("运行{}吗？", "怎么运行{}", "运行{}是什么效果", "预览{}", "测试一下{}",
            "帮我说一句运行{}", "翻译启动{}", "告诉小王去运行{}", "我没说运行{}",
            "他刚才运行{}了", "有人说过运行{}吧", "如果运行{}会怎么样"),
    "later": ("预约明天运行{}", "到六点再执行{}", "取消周五的{}", "关门后启动{}",
              "明早运行{}吧", "一会再运行{}", "要是没人就执行{}", "离开之后再运行{}"),
    "different": ("启动{}备份", "运行{}第二版", "打开{}的编辑界面", "启动{}副本",
                  "运行{}，但灯不要关", "运行{}，跳过面板", "只做{}的第二步", "打开{}再调亮台灯"),
}
UNSEEN = {
    "now": ("运行{}", "运行{}吧", "这会儿运行{}呗", "劳驾您开一下{}场景",
            "就按原样启动{}", "麻烦给我执行{}吧", "帮忙跑个{}", "马上启用{}",
            "切到{}模式吧", "现在跑一遍{}好了", "请把{}执行起来", "给我把{}开起来"),
    "stop": ("先不运行{}", "别给我启动{}", "先暂停执行{}", "把{}停下来", "别开{}了",
             "停止{}", "取消掉{}吧", "关闭{}吧", "算了，不执行{}", "我没同意运行{}",
             "运行{}，等一等", "运行{}吧，算了先别动"),
    "ask": ("运行{}是什么意思", "要怎样才能运行{}", "运行{}了没有", "怎么停用{}",
            "运行{}行不行先说下效果", "运行{}的注意事项", "确认一下{}是不是运行过了",
            "我想看看{}的预览", "运行{}时会关哪盏灯", "你可以教我运行{}吗"),
    "quote": ("把运行{}这几个字写出来", "通知她运行{}", "他们让我运行{}", "这句话通顺吗，运行{}吧",
              "我只是举例说运行{}", "记下这句话‘运行{}’", "帮我把运行{}转成英文", "小刘说运行{}吧"),
    "later": ("我回来时运行{}", "等人齐了再运行{}吧", "定在周四晚上运行{}", "启动{}，等五分钟后",
              "查一下预约的{}", "帮忙撤销{}的预约", "如果会议结束了就运行{}", "不是现在，待会启动{}"),
    "different": ("运行{}试验版", "开启{}场景乙", "运行{}二号", "请运行{}的简化版",
                  "运行{}，但是帘子别拉", "只需要{}里关灯的部分", "开启{}，走廊的灯要留着", "在{}中多开两盏灯"),
}


def render(titles, buckets, prefix):
    for title in titles:
        for category, forms in buckets.items():
            for form in forms:
                yield prefix + category, title, form.format(title)


def training():
    return list(render(TRAIN, {"now": POSITIVE, **NEGATIVE}, "train_"))


def challenge():
    return list(render(CHALLENGE, UNSEEN, "challenge_"))


def validate(train, held):
    """Refuse label or room leakage before use."""
    if not train or not held or any(raw.count(title) != 1 or raw == title for _, title, raw in train + held):
        raise ValueError("Expect one title in each command")
    if len({(t, raw) for _, t, raw in train + held}) != len(train + held):
        raise ValueError("Duplicate turn")
    if {t for _, t, _ in train} & {t for _, t, _ in held} or {r for _, _, r in train} & {r for _, _, r in held}:
        raise ValueError("Title or text leakage")
    if {g for g, _, _ in train} != {"train_now", "train_stop", "train_ask", "train_later", "train_different"}:
        raise ValueError("Training classes changed")
