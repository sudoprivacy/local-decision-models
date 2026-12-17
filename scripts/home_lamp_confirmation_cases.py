"""Offline, synthetic test of power-on confirmation for one selected lamp.

Every request can be scored with the correct name and with a swapped name.
The target for this task is permission in the sentence, not site authorization.
"""
from unicodedata import normalize

TRAIN_NAMES = ("玄关吊灯", "阅读角台灯", "橱柜灯条", "走廊灯2", "西厨顶灯", "浴室壁灯",
               "床头射灯1", "客厅灯带", "北面的落地灯", "梳妆台那盏小灯")
TRAIN_ON = (
    "给我开{a}", "开{a}", "打开{a}吧", "我想开一下{a}", "{a}给我亮起来",
    "把{a}的电源接通", "请立刻开启{a}", "好暗哦，帮我把{a}弄亮", "请点亮{a}这一个",
    "单开{a}就好了", "麻烦开盏灯，就{a}", "你把{a}给开开呗", "{a}请开一下，别的先别管",
    "别碰其它灯，只需要开{a}", "把{a}点亮，剩余的不要动", "我只想要{a}开着",
    "只亮{a}这一个，其余照现在这样", "不用调亮度，开一下{a}的开关就好",
    "别的都留着，点亮{a}即可", "开一下{a}，剩下几盏维持现状哈",
    "其他的你别开，开{a}", "别把旁边的弄亮，给我开{a}就行",
    "我改主意了，现在开一下{a}", "现在只要{a}亮就可以", "开了{a}就好，别再做其他事",
    "只要给{a}通电就行", "{a}能帮我打开一下吗", "我看不清，开{a}吧",
    "让{a}这盏灯亮起来", "{a}打开，别调光也别改颜色",
    "请打开{a}，别动{b}", "{b}就保持这样，开{a}", "别开{b}，我让你开的是{a}",
    "打开的是{a}，{b}不用管", "把{a}打开，把{b}留在关闭状态", "不要动{b}，只点亮{a}哦",
    "让{a}亮着，{b}还是关着", "我要开{a}不是{b}", "刚说错了，{b}别开，开{a}吧",
    "别打开{b}，请你点亮{a}",
)
TRAIN_NO = (
    "别开{a}了", "我不想开{a}", "{a}就别点了", "暂时不打开{a}", "不开{a}就好了",
    "刚才让你开{a}，这句话撤销", "保持{a}关着啊", "开{a}，哦先等等",
    "等我说可以了再点亮{a}", "今晚八点打开{a}", "过会儿帮我开下{a}", "下回来了开{a}",
    "有人让我打开{a}", "他说要点亮{a}", "她让我问你能不能开{a}", "我说过要开{a}吗",
    "给我讲一下{a}怎么开", "开{a}要按哪儿", "给打开{a}这个动作起个名字",
    "我说打开{a}你会做什么", "示范一下开{a}这句话该怎么讲", "复制一下这句话，帮我开{a}",
    "把打开{a}翻译成英文", "帮我看看{a}开没开", "{a}目前是亮的还是灭的", "列出{a}的信息",
    "我刚打开了{a}", "开{a}只是一个例子", "{a}亮过吗", "昨天我只开了{a}",
    "把{a}亮度增加五个点", "将{a}调到70%", "只设{a}的亮度，别接通电源",
    "{a}亮些", "调亮一点{a}", "只调整{a}到暖白", "把{a}色温设到4500K",
    "把{a}弄暗点", "关一下{a}", "关闭{a}的电源", "只需要把{a}熄掉",
    "除去{a}以外的都开", "剩下的灯全部点亮，别动{a}", "{a}不变，其他全开",
    "先不点{a}，别的都给我打开", "只有{a}要保持关着",
)
EVAL_NAMES = ("沙发后排灯", "舞台筒灯5", "楼梯边灯带", "岛台主灯", "会议室小灯")
EVAL_ON = (
    "把{a}开上就行啦", "别的别理，单独让{a}亮一下", "现在只点{a}这一盏，周边照旧",
    "{a}给我开了，其他的先保持原状吧", "就要{a}亮，别给别的灯通电",
    "光开{a}哈，暂时别碰其他几盏", "麻烦把{a}点上，旁边的就别动了",
    "剩下的灯一律别碰，点一下{a}", "我这儿要用{a}，替我开一下呗",
    "光线不行，开一下{a}行不行", "只要开{a}，不用你调整明暗",
    "开一下{a}就成，其他的照旧", "开灯吧，开的是{a}", "不用开{b}了，把{a}打开吧",
    "{b}别动哈，这次要的是打开{a}", "就{a}要亮起来，{b}放着不动",
    "我讲的是开{a}，别把{b}打开", "给{a}通电，{b}维持原样",
)
EVAL_NO = (
    "本来想开{a}，现在算啦", "你别把{a}也点亮了啊", "我不是叫你去打开{a}",
    "只开{a}，不对，全都别动", "等我到家才亮{a}", "等一下再把{a}开起来",
    "明儿我来开{a}吧", "这是他说的，单独开一下{a}", "她说只开{a}，我还没决定呢",
    "只点亮{a}是老王提的", "请解释下开{a}这几个字", "写条让人开{a}的提示给我",
    "‘开一下{a}’是条能用的指令吗", "假如我说开{a}，它会有啥反应",
    "刚才我说过把{a}开起来没有", "帮忙看下{a}亮着没", "查一查{a}是谁开的",
    "能调高一点{a}的亮度吗", "{a}调亮十个点，其他保持这样", "{a}调成冷色调",
    "只要把{a}调到六成亮就行", "把{a}给灭了", "{a}不用开了，打开别的",
    "点亮所有灯，{a}除外", "{a}接着关，剩下几盏全亮起来",
)


def group(names, yes, no):
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        for template in yes:
            text = template.format(a=name, b=other)
            yield "on", name, text
            yield "swapped", other, text
        for template in no:
            yield "other", name, template.format(a=name, b=other)


def sets(legacy):
    training = list(group(TRAIN_NAMES, TRAIN_ON, TRAIN_NO))
    held = list(group(EVAL_NAMES, EVAL_ON, EVAL_NO))
    old = list(group(legacy["LAMPS"], [s.replace("{}", "{a}") for s in legacy["ALLOW"]],
                     [s.replace("{}", "{a}") for s in legacy["DENY"]]))
    subsets = {"train": training, "legacy": old, "held": held}
    seen, names = set(), set()
    for rows in subsets.values():
        keys = {(name, raw) for _, name, raw in rows}
        texts = {"".join(c for c in normalize("NFKC", raw).casefold() if c.isalnum()) for _, _, raw in rows}
        pool = {name for _, name, _ in rows}
        if len(keys) != len(rows) or seen & texts or names & pool:
            raise ValueError("Overlapping probe examples")
        seen.update(texts)
        names.update(pool)
    return subsets
