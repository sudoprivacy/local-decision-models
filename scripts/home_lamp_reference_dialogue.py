"""Compositional lamp requests for testing politeness, scope and speech act separately."""

from home_family_review_cases import assert_disjoint, normalized
from home_lamp_reference_review import datasets


def dialogue_pairs(*, test=False):
    """Every question and its counterpart share both the target and the proposed action."""
    if test:
        names = ("露台灯带", "镜面灯", "书桌吊灯", "地面线灯")
        references = (("index", "第一个{}"), ("place", "贴着窗子的{}"), ("many", "这两根{}"), ("name", "{}"))
        effects = (
            ("power", "把{}给开了"), ("power", "把{}给关了"),
            ("level", "让{}再亮些"), ("level", "让{}暗些"),
            ("temperature", "把{}弄暖些"), ("temperature", "把{}换成冷光"),
        )
        voices = (
            ("劳驾你现在{}好吗", "能说一下该怎么{}好吗"),
            ("能否麻烦你{}呢", "她问能否麻烦你{}呢"),
            ("{}，现在可以吗", "{}，现在先不用了"),
        )
    else:
        names = ("栏杆灯带", "投影墙灯", "地脚灯", "圆顶灯", "厨柜灯", "夜灯")
        references = (("index", "{}二号"), ("place", "靠里的那盏{}"), ("many", "所有的{}"), ("name", "{}"))
        effects = (
            ("power", "开一下{}"), ("power", "关一下{}"),
            ("level", "把{}调亮一点"), ("level", "把{}调暗些"),
            ("temperature", "给{}调暖些"), ("temperature", "给{}调冷一点"),
        )
        voices = (
            ("可以帮忙{}吗", "可以教我怎么{}吗"),
            ("麻烦你现在{}行不行", "小张问麻烦你现在{}行不行"),
        )
    for name in names:
        for kind, pattern in references:
            target = pattern.format(name)
            for attribute, verb in effects:
                requirement = verb.format(target)
                for direct, indirect in voices:
                    yield (kind, attribute, direct.format(requirement)), ("hold", "hold", indirect.format(requirement))


def dialogue_sets():
    train, held, replay = datasets()
    new = [row for pair in dialogue_pairs() for row in pair]
    test = [row for pair in dialogue_pairs(test=True) for row in pair]
    assert_disjoint(train + new, held + replay + test)
    assert_disjoint(held + replay, test)
    if len({normalized(raw) for _, _, raw in test}) != len(test):
        raise ValueError("Overlapping spoken evaluation questions")
    return train + new, held, replay, test


def paired_report(cases, predictions):
    """Require a correct positive and hold on its paired foil. Count abstentions separately."""
    cases, predictions = list(cases), list(predictions)
    if not cases or len(cases) % 2 or len(predictions) != len(cases):
        raise ValueError("Expected one prediction per member of complete pairs")
    totals = dict(pairs=0, requests=0, controls=0, both=0, missing=0, false_positive=0)
    for i in range(0, len(cases), 2):
        request, foil = cases[i:i + 2]
        if request[0] == "hold" or foil[:2] != ("hold", "hold") or request[2] == foil[2]:
            raise ValueError("Expected an active request and a different control")
        direct, control = predictions[i:i + 2]
        positive = direct == "/".join(request[:2])
        negative = control == "hold/hold"
        totals["pairs"] += 1
        totals["requests"] += positive
        totals["controls"] += negative
        totals["both"] += positive and negative
        totals["missing"] += (direct is None) + (control is None)
        totals["false_positive"] += control is not None and not negative
    return totals
