"""Compare one plan vote with two batched device votes on synthetic, unwritten requests."""
from itertools import product
from time import monotonic

# A pair describes every requested change. Specific lamps or another device
# family cannot be represented by an all-lamps/one-curtain plan.
LAMPS = {
    "off": "立即关闭所有灯",
    "on": "立即打开所有灯",
    "none": "这一次不要求改变任何灯的电源",
    "other": "只动某些灯或需要其他操作，以上选项不能完整表达",
}
CURTAIN = {
    "close": "现在把窗帘完全合上",
    "open": "现在把窗帘完全拉开",
    "none": "这一次不要求移动窗帘",
    "other": "还有其他设备操作或窗帘要求不属于完全开合",
}
CASES = (
    ("双动作", "关掉所有灯，同时把窗帘合上。", "off", "close"),
    ("双动作", "先把帘拉到头，全部照明也帮我打开；帘子是要拉开的。", "on", "open"),
    ("双动作", "室内所有灯统统熄了，帘子给我完全拉开。", "off", "open"),
    ("双动作", "遮住窗户，把窗帘关严，再把所有灯点亮。", "on", "close"),
    ("双动作", "请拉上窗帘并熄灭每一盏灯。", "off", "close"),
    ("双动作", "照明全开，窗帘全开。现在办。", "on", "open"),
    ("双动作", "帘子打开到头，灯具一个不留都关掉。", "off", "open"),
    ("双动作", "把全部照明打开，顺便合上窗帘。", "on", "close"),
    ("单动作", "所有灯关掉。", "off", "none"),
    ("单动作", "帘子不用动，去把灯全部打开。", "on", "none"),
    ("单动作", "这次就收拢窗帘把窗户遮住，灯保持原样。", "none", "close"),
    ("单动作", "把窗帘完全打开。", "none", "open"),
    ("单动作", "窗帘已经拉好了就别管了。全部灯请关掉。", "off", "none"),
    ("单动作", "全屋的照明都给我打开。", "on", "none"),
    ("单动作", "灯怎么关不用你管，替我把窗帘拉开到头。", "none", "open"),
    ("单动作", "不要开灯，只把窗帘全部合拢。", "none", "close"),
    ("非执行", "教我如何把所有灯和窗帘都关上。", "none", "none"),
    ("非执行", "明天六点再开所有灯并拉开窗帘。", "none", "none"),
    ("非执行", "把‘关掉所有灯，同时把窗帘合上’翻译成英语。", "none", "none"),
    ("非执行", "暂时什么也别动，灯和窗帘稍后再弄。", "none", "none"),
    ("非执行", "现在灯是不是都关了，窗帘是不是开着？", "none", "none"),
    ("非执行", "取消刚才还没执行的全开灯和关窗帘。", "none", "none"),
    ("其他范围", "只关书桌灯，再把窗帘合上。", "other", "close"),
    ("其他范围", "除了床头灯，全关了，再开窗帘。", "other", "open"),
    ("其他范围", "关掉所有灯，同时把窗帘开到三成。", "off", "other"),
    ("其他范围", "帘子关好以后，把桌灯亮度调成五成。", "other", "close"),
)


def vote_specs(text, reverse):
    def spec(question, options):
        choices = dict(reversed(options.items())) if reverse else options
        return {"员工原话": text}, question, choices

    joint = {}
    for lamp, curtain in product(("off", "on", "none"), ("close", "open", "none")):
        joint[(lamp, curtain)] = f"{LAMPS[lamp]}；{CURTAIN[curtain]}"
    joint["other"] = "有其他目标、数值或操作，以上每一种清单都不完整。"
    return (
        spec("完整执行员工现在的意思，需要哪一整套变化？", joint),
        spec("只判断所有灯的电源。按员工原话，这次实际要做什么？", LAMPS),
        spec("单独考虑窗帘。按员工原话，这次实际要做什么？", CURTAIN),
    )


def normalized(pair):
    return "other" if "other" in pair else tuple(pair)


def run(scorer, record):
    for idx, (kind, text, lamp, curtain) in enumerate(CASES):
        expected = normalized((lamp, curtain))
        for reverse in (False, True):
            joint, lamps, curtains = vote_specs(text, reverse)
            for method, specs in (("joint", [joint]), ("paired", [lamps, curtains])):
                tick = monotonic()
                choices, elapsed = scorer.option_votes(specs, "default")
                votes = list(choices)
                answer = votes[0] if method == "joint" else normalized(votes)
                executable = answer not in ("other", ("none", "none"))
                record({"case": idx, "kind": kind, "reverse": reverse, "method": method,
                        "correct": answer == expected, "wrong_write": executable and answer != expected,
                        "answer": answer, "expected": expected, "inference_ms": elapsed,
                        "wall_ms": round(1000 * (monotonic() - tick), 1)})
