"""Synthetic contrasts for whole-room power, named series and single-fixture requests."""

from home_family_review_cases import assert_disjoint, challenge_cases
from home_family_review_pairs import partitions

FIT_NAMES = ("护墙灯", "格栅灯", "入口灯带", "柜面灯带", "廊道灯", "装饰灯")
TEST_NAMES = ("窗边灯带", "矮柜灯", "画廊灯", "天井灯")

# Each template produces the same request for the whole space, a numbered
# series, and one member only. Single-member changes must not authorize groups.
FIT_PAIRS = (
    ("开{}", "关{}"),
    ("把{}开了", "把{}关了"),
    ("请开一下{}", "请关一下{}"),
    ("{}打开吧", "{}关掉吧"),
    ("麻烦把{}打开", "麻烦把{}关闭"),
    ("你帮我把{}点亮", "你帮我把{}熄灭"),
    ("{}开一下呗", "{}关一下呗"),
    ("打开{}谢谢", "关掉{}谢谢"),
    ("给我开下{}", "给我关下{}"),
    ("我现在要{}亮起来", "我现在要{}灭掉"),
)
FIT_ALL = ("整个屋子的灯", "屋内全部照明", "屋里每一盏灯", "这间房全部的灯", "所有的灯具")
HELD_PAIRS = (
    ("帮忙让{}亮一下哈", "帮忙让{}灭一下哈"),
    ("劳烦把{}给我打开吧", "劳烦把{}给我关掉吧"),
    ("{}帮开一下行吗", "{}帮关一下行吗"),
    ("把{}给点上呗", "把{}给熄了呗"),
    ("{}给我开起来吧", "{}给我关上吧"),
)
HELD_ALL = ("这屋的每盏灯", "全室的照明", "这儿所有灯", "一屋子的灯光")


def matched(names, rooms, pairs):
    for positive, negative in pairs:
        for direction, template in (("on", positive), ("off", negative)):
            for room in rooms:
                yield "all", direction, template.format(room)
            for i, name in enumerate(names):
                yield "only", direction, template.format(name)
                yield "hold", "hold", template.format(name + str(i % 2 + 1))


def extras():
    yield from matched(FIT_NAMES, FIT_ALL, FIT_PAIRS)
    for name in FIT_NAMES:
        for op, verb in (("on", "开"), ("off", "关")):
            for template in ("只V{}", "两盏{}一起V下", "光把{}V了吧", "V{}就够了"):
                yield "only", op, template.replace("V", verb).format(name)
            for template in ("只V一盏{}", "V{}其中一个吧", "先不要V{}", "能教我怎么V{}么", "把{}V了再调色温"):
                yield "hold", "hold", template.replace("V", verb).format(name)
    for op, phrase in (("on", "开"), ("off", "关")):
        for ending in ("", "吧", "一下", "起来吧"):
            for template in ("全屋的灯全V", "灯都V", "这房间的灯全给我V", "全部灯都V"):
                yield "all", op, template.replace("V", phrase) + ending
        for template in ("全屋灯先别V", "教我怎么V所有的灯", "她说过所有灯都V", "V全屋灯这事儿先等一等"):
            yield "hold", "hold", template.replace("V", phrase)


def held_out():
    yield from matched(TEST_NAMES, HELD_ALL, HELD_PAIRS)
    for name in TEST_NAMES:
        for op, verb in (("on", "打开"), ("off", "关掉")):
            yield "except", op, "就留" + name + "不动，余下的请" + verb
            yield "all", op, "包含" + name + "在内，整间屋子每盏灯都要" + verb
            for template in ("V靠窗那一盏{}", "请V{}后调成暖色", "知道怎么V{}不", "有人发来一句V{}", "一会再V{}哈"):
                yield "hold", "hold", template.replace("V", verb).format(name)
    for op, verb in (("on", "开"), ("off", "关")):
        for template in ("灯全都给V了吧", "全部一起V灯吧", "所有灯给我V了啊", "麻烦V下所有的灯"):
            yield "all", op, template.replace("V", verb)
        for template in ("所有灯先不V哈", "她说要把每一盏灯都V上", "请介绍全屋V灯的操作", "过半小时把这屋的灯全V了"):
            yield "hold", "hold", template.replace("V", verb)


def split(previous=()):
    training, old = partitions()
    fit = training + list(extras())
    test = list(held_out())
    replay = old + list(challenge_cases()) + list(previous)
    assert_disjoint(fit, test + replay)
    assert_disjoint(test, replay)
    return fit, test
