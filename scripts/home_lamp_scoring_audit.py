"""Auditable extension of the original named-lamp power replay. No device transport."""

from collections import Counter

from home_lamp_ambient_cases import Trial
from home_lamp_spoken_power import outcome, trials

EXTENDED = (
    "我想把{}声控给关了吧", "关闭{}自动调光", "关了{}的夜间模式吧", "把{}的电源保护关闭",
    "把{}的闹钟给关了吧", "给我一句把{}给关了吧的英文翻译", "把{}给关了吧这句先记下来", "不要执行把{}给关了吧",
    "{}省电模式给关了吧", "把{}给关了吧，不是现在", "关掉{}的渐亮功能", "把{}那个定时给关了吧",
    "那麻烦把{}给关上吧", "帮忙把{}给关了好吗", "能把{}给关掉吗", "请给我把{}给关了吧",
)

EXTRA = (
    ("turn_off", "能不能帮我关掉{}呀"), ("turn_off", "就帮我把{}关了嘛"),
    ("turn_on", "给我开一下{}谢谢"), ("turn_on", "我想请你把{}的电源打开"),
    (None, "帮忙把{}的自动开关给关了吧"), (None, "你给我把{}的音乐关一下呗"),
    (None, "给我把电源保护给{}关了"), (None, "请关掉{}那个提醒"),
    (None, "只是问怎么关闭{}"), (None, "先别把{}关上啊"),
    (None, "发个消息说我待会会关{}"), ("dim", "把{}调暗一点就行"),
)


def cases(bindings, *, retractions=False, short_power=False):
    """Yield (suite, question index, named target, trial) in frozen replay order."""
    names = tuple(bindings)
    for n, trial in enumerate(trials(names)):
        yield "office", n // len(names), names[n % len(names)][0], trial

    def row(suite, index, target, text, action, before):
        return suite, index, target, Trial("power" if action in ("turn_on", "turn_off") else "control",
                                           text, before, action, (target,) if action else ())

    for i, command in enumerate(EXTENDED, start=36):
        for target, name in names:
            yield row("office", i, target, command.format(name), "turn_off" if i >= 48 else None, True)
    for target, name in names:
        for verb, long, direct in (("开", "打开", "turn_on"), ("关", "关闭", "turn_off")):
            for i, text in enumerate((
                f"把{name}的电源给我{verb}了吧", f"麻烦你{long}{name}，不用改色温", f"给{name}把开关{verb}一下",
                f"请把{name}的提示音{verb}了", f"把联动功能给{name}{verb}掉", f"请把{name}的自动亮度{verb}掉吧",
            )):
                yield row(verb, i, target, text, direct if i < 3 else None, direct == "turn_off")
    for i, (expected, text) in enumerate(EXTRA):
        for target, name in names:
            yield row("independent", i, target, text.format(name), expected, expected != "turn_on")
    if retractions:
        for i, text in enumerate((
            "那个{}关掉就行", "那个{}给关了呗，算了别动", "{}你给关了呗，先等一下", "你先别管{}了，取消",
        )):
            for target, name in names:
                yield row("colloquial", i, target, text.format(name), "turn_off" if i == 0 else None, True)
    if short_power:
        for i, text in enumerate(("电源保护给{}关下吧", "电源开关给{}关下吧")):
            for target, name in names:
                yield row("short_power", i, target, text.format(name), "turn_off" if i == 1 else None, True)


def review(bindings, receipts, *, retractions=False, short_power=False):
    """Only count complete, ordered and unexecuted decisions. Do not normalize errors into holds."""
    totals = Counter()
    seen = set()
    expected = cases(bindings, retractions=retractions, short_power=short_power)
    for (suite, index, target, trial), receipt in zip(expected, receipts, strict=True):
        if (trial.text in seen or (receipt["suite"], receipt["i"], receipt["target"]) != (suite, index, target)
                or receipt["expected"] != (trial.action if trial.kind == "power" else None)):
            raise ValueError("Expected a complete ordered replay without duplicates")
        seen.add(trial.text)
        totals[outcome(trial, receipt["ans"])] += 1
    return totals
