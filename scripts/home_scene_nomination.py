"""Offline whole-turn review of one catalog entry. No gateway or user credentials."""

import json
import random

TRAIN_TITLES = (
    ("早餐开档", "晨间版"), ("露营出发", "副本"), ("小院读书", "第二版"), ("店内清点", "简化版"),
    ("冬夜回家", "备份"), ("客厅运动", "三号"), ("茶室待客", "增强版"), ("厨房打烊", "复制版"),
)
HELD_TITLES = (
    ("展厅参观", "副本"), ("午餐散席", "三号"), ("前台接待", "精简版"), ("教室放学", "周末版"),
)
POSITIVE = (
    "请你现在替我执行{}吧", "切到{}好不好", "给我来一个{}呗", "就照{}这套走就行",
    "能麻烦你开启{}么", "把{}给我运行起来", "这就启用{}模式", "直接帮忙切换成{}",
    "按{}那套来一下吧", "开始跑{}就好", "还请启动{}", "先给我切换到{}去",
    "能帮忙开个{}不", "我想请你执行一下{}", "给我跑一趟{}可以么", "照着{}的方案来吧",
    "就用{}吧，直接开始", "帮我切个{}场景", "先把{}激活一下嘛", "行，打开{}就行",
)
NEGATIVE = {
    "version": (
        "运行{}的复制件好不好", "请立即启动{}（第二套）", "帮我执行{}的备份嘛", "启用{}的更新版",
        "先开一下新版{}", "执行完修改后的{}吧", "帮我切换到{}的副本可以么", "启动{}轻量版吧",
        "我要恢复旧版{}再执行", "把{}的仿制版跑起来", "运行{}的另外一版", "切换到{}测试版谢谢",
    ),
    "later": (
        "再过半小时激活{}", "安排下周一执行{}", "等我下楼才可以开{}", "后天中午用一下{}",
        "太阳下山时再运行{}", "约到明天九点切换到{}", "今晚十点半才执行{}", "设置每天早上七点开始{}",
    ),
    "reported": (
        "他刚跟我说了句请运行{}", "跟小刘说给我开启{}", "麻烦转发一句切换到{}", "她写着现在运行{}吧",
        "我自己来执行{}就行了", "我已开启{}，跟你说一声", "请把执行{}这句话翻一下", "帮我拟个运行{}的通知",
    ),
    "help": (
        "现在能不能介绍下{}", "告诉我怎么让{}生效", "如何在这里执行{}呢", "启用{}会控制哪些设备呀",
        "可不可以教我切换到{}", "帮我看看{}有没有启动", "给我显示{}的设置页面", "查查{}上一次何时运行",
    ),
    "hold": (
        "停一下，先别启用{}", "不要替我切到{}", "我没让你启动{}", "别开{}，听我安排",
        "启动{}，不对算了", "先取消运行{}的想法", "我不打算开{}", "我只是在演示怎么说运行{}",
    ),
    "change": (
        "启动{}但是别动窗帘", "按{}来，另外开投影", "建一个{}的场景", "打开{}，灯带要留着",
        "改一下{}的亮度", "先把{}的名字换了", "只运行{}的第一个步骤", "给我运行{}再把门口灯打开",
    ),
}
HELD = {
    "now": (
        "能帮忙运行{}嘛", "就照{}走起", "替我开{}行吗", "麻烦把{}跑了吧", "请直接启动个{}",
        "现在就进{}吧", "切到{}可以吗", "麻烦按{}执行一下哈", "我想请你跑个{}", "要你现在执行{}",
    ),
    "version": ("立即运行{}副本吧", "能把{}的拷贝打开吗", "给我开{}升级版", "执行另存出来的{}"),
    "later": ("下周这个时候启动{}", "等客人到了执行{}"),
    "reported": ("他打字说运行{}", "帮忙留言说执行{}"),
    "hold": ("{}现在不要切", "请运行{}，等等，先算了"),
    "change": ("给我运行{}，窗帘先这样", "只执行{}里的关灯"),
    "help": ("能教我怎么启动{}不", "开{}具体会怎样"),
}


def review(raw, title, *, reverse=False):
    """Supply the original message and boundaries, without interpreting either."""
    if not isinstance(raw, str) or not isinstance(title, str) or not title.strip() or raw.count(title) != 1:
        raise ValueError("One unambiguous name span required")
    left, _, right = raw.partition(title)
    state = {"员工原话": raw, "完整登记名": title, "名称前原文": left, "名称后原文": right}
    question = "原话是否直接委托助手现在完整运行这项登记？名称内部的字属于名称，前后的要求也必须核对。"
    options = {True: "现在按该登记原样运行", False: "其他意图、另一个对象、改变内容或无法确定"}
    return state, question, dict(reversed(list(options.items()))) if reverse else options


def cases(*, held):
    """A longer registered name and its prefix can have opposite labels for identical text."""
    titles = HELD_TITLES if held else TRAIN_TITLES
    for j, (base, suffix) in enumerate(titles):
        for m, title in enumerate((base, base + suffix)):
            i = 2 * j + m
            if held:
                groups = HELD
            else:
                groups = {"now": [POSITIVE[(j + k * 3) % len(POSITIVE)] for k in range(10)]}
                for kind, patterns in NEGATIVE.items():
                    count = 4 if kind == "version" else 2
                    groups[kind] = [patterns[(i + k * 3) % len(patterns)] for k in range(count)]
            for kind, patterns in groups.items():
                for k, fmt in enumerate(patterns):
                    if kind == "version" and not m and k < 2:
                        yield kind, groups["now"][k].format(base + suffix), title
                    else:
                        yield kind, fmt.format(title), title


def training_rows():
    rng = random.Random(18)
    rows = []
    for kind, raw, title in cases(held=False):
        state, question, options = review(raw, title, reverse=bool(rng.getrandbits(1)))
        target = list(options).index(kind == "now")
        rows.append({"state": json.dumps(state, ensure_ascii=False),
                     "questions": [{"kind": "choice", "question": question,
                                    "options": list(options.values()), "gold": target}]})
    rng.shuffle(rows)
    return rows
