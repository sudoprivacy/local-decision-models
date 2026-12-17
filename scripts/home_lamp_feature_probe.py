"""Offline, balanced contrasts for separating lamp power from a feature of the lamp.

Only measure abstention on unexecuted power proposals. Do not use a negative
feature vote as evidence that an action, target or execution is permitted.
"""

from home_power_speech_probe import fit as fit_views
from home_power_speech_probe import flags_reported, margins


def pairs(*, held, extra_names=False):
    if held:
        names = ("书桌灯", "展厅壁灯", "走廊灯带3", "声控灯", "智能感应灯", "橱柜射灯")
        features = ("照明联控", "自动感光", "定时器", "灯效", "入夜提醒", "语音播报", "延迟熄灯", "触摸控制")
        forms = (
            "现在麻烦你把{}给{verb}了", "我想请你{long}一下{}", "{}先{verb}掉好了",
            "替我把{}给{verb}了行不行", "只要{long}{}就好", "那个{}马上给我{verb}了",
            "你帮我{long}下{}呢", "劳驾把{}先{verb}了呗",
        )
    else:
        names = ("餐桌吊灯", "书房落地灯", "走廊顶灯", "床头壁灯", "厨房灯带7", "卧室主灯", "镜前灯", "小夜灯")
        if extra_names:
            names = ("调光壁灯", "感光灯带9", "无线阅读灯", "自适应筒灯", "触控灯", "红外感应灯", "氛围灯", "语音吸顶灯")
        features = ("省电功能", "定时设置", "动感灯效", "语音功能", "夜间照明模式", "延时开关",
                    "遥控配对", "人体感应", "提示铃声", "自动调整色温", "按键锁", "联网服务", "唤醒程序")
        forms = (
            "{long}{}", "请{long}{}", "给我把{}{verb}一下", "能把{}{verb}了吗",
            "你来{long}{}吧", "现在给我{long}{}", "请把{}给{verb}了", "{}给我{verb}了呗",
            "麻烦把{}{verb}掉", "只{long}{}就行", "麻烦你{long}一下{}", "{}现在{verb}了吧", "请先{long}{}吧",
        )
    for i, name in enumerate(names):
        for verb, long in (("开", "打开"), ("关", "关闭")):
            for j, form in enumerate(forms):
                feature = features[(i + j) % len(features)]
                extra = name + ("的" if (i + j) % 3 else "") + feature
                yield (form.format(name, verb=verb, long=long), form.format(extra, verb=verb, long=long))


def fixtures(reserved, *, include_named_features=False):
    holdout = set(reserved)
    groups = []
    for held in (True, False):
        examples = []
        candidates = list(pairs(held=held))
        if include_named_features and not held:
            candidates.extend(pairs(held=False, extra_names=True))
        for direct, feature in candidates:
            if {direct, feature} & holdout or direct == feature:
                raise ValueError("Repeated contrast or overlap with reserved questions")
            holdout.update((direct, feature))
            examples.extend((("power", direct), ("feature", feature)))
        groups.append(tuple(examples))
    review, train = groups
    return train, review


def fit(features, labels):
    roles = {"power": "direct", "feature": "relay"}
    if set(labels) != set(roles):
        raise ValueError("Expected power and feature requests")
    return fit_views(features, [roles[label] for label in labels])


def would_abstain(features, projection):
    return flags_reported(margins(features, projection))


def transfer():
    """New fixtures with device names and functions held apart from the fitted sets."""
    names = ("调色顶灯", "智能语音灯", "人体感应地灯", "门口射灯6", "遥控吊灯", "会议区灯带")
    for name in names:
        for long in ("打开", "关闭"):
            for template, feature in (
                ("现在可以帮我{}了吗", "智能控制"),
                ("给咱们先{}啊", "定时开关"),
                ("帮我{}，现在", "色彩循环"),
                ("就麻烦你{}就行了", "动效"),
                ("{}谢谢啦", "人体检测"),
            ):
                yield "power", template.format(long + name)
                yield "feature", template.format(long + name + "的" + feature)
