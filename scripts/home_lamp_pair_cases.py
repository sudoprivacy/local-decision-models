"""Synthetic contrasts for two explicit lamp references in utterance order."""
from unicodedata import normalize

TRAIN = (
    ("台阶灯1", "台阶灯2"), ("橱柜吊灯", "壁龛灯条"), ("书桌灯", "窗台灯"),
    ("壁画上的灯", "立灯"), ("厨房顶灯", "餐厅吊灯"), ("走廊小夜灯", "床头壁灯"),
    ("阳台顶灯", "厨房顶灯"), ("玄关灯2", "玄关灯1"), ("鞋柜小灯", "门廊灯"),
    ("落地灯", "北侧阅读灯"), ("壁龛灯条", "橱柜吊灯"), ("床头壁灯", "走廊小夜灯"),
)

UNSEEN = (
    ("置物架灯", "浴缸顶灯"), ("展示柜灯3", "展示柜灯1"), ("厨房主照明", "休息室灯"),
    ("庭院东灯", "西边过道灯"), ("床尾氛围灯", "镜前灯条"), ("展示柜灯1", "展示柜灯3"),
)

# A and B are slots in spoken order, independent of inventory order or model votes.
FIRST = (
    "麻烦{d}{a}，{b}放着别动", "只{v}{a}，{b}不用管", "{d}{a}，别管{b}",
    "{a}请{d}，{b}留着", "帮我{v}下{a}，保持{b}", "{d}{a}就成，{b}不变",
    "我要{v}{a}，不要{v}{b}", "只把{a}{d}，{b}原样不动", "把{a}{d}，{b}照旧",
    "{v}{a}，{b}别动", "我只想{v}{a}啊，{b}保持现状", "请{d}{a}，{b}还是老样子",
    "{a}{d}一下，{b}不要动它", "{v}{a}就行了，{b}保持不变", "要{v}的是{a}不是{b}",
    "{a}麻烦你{v}一下，别碰{b}", "{d}{a}。{b}不操作", "只需要{v}{a}，{b}那边不变",
)
SECOND = (
    "{a}别动，把{b}{d}", "保持{a}现在这样，给我{v}{b}", "{a}照旧，只{v}{b}",
    "{a}继续保持，麻烦{d}{b}", "不用动{a}，给{b}{v}一下", "别{v}{a}，{d}{b}就行",
    "{a}留着不动，帮我{v}{b}", "{a}不要操作，我只想{v}{b}", "{a}保留原状，{b}请{d}",
    "不是要{v}{a}，是让你{v}{b}", "先别管{a}，麻烦{v}一下{b}", "{a}不变，{d}{b}吧",
    "我没要{v}{a}，我要{v}的是{b}", "别动{a}，{b}{d}", "{a}还是原来那样，{b}帮忙{v}一下",
    "{a}你就放着吧，{d}{b}", "{a}原样，{b}{d}就行了", "不碰{a}，只需要{d}{b}",
)
BOTH = (
    "{d}{a}跟{b}吧", "{a}和{b}一起{d}", "{v}{a}，顺便{v}一下{b}",
    "请将{a}、{b}都{d}", "{a}还有{b}都{v}一下", "麻烦把{a}和{b}{d}，其余灯保持",
    "一起{v}{a}和{b}", "{d}{a}，{b}也{d}", "就要{v}{a}和{b}这两盏",
    "{a}{d}，然后再{v}{b}", "只{v}{a}跟{b}，不用管其他的", "{a}、{b}全{v}了",
    "把{a}给我{d}，{b}也是", "让{a}和{b}一起{v}，别动别的", "{v}{a}和{b}两盏",
    "麻烦{d}{a}和{b}", "其他都照旧，{v}{a}和{b}就好", "帮我{v}{a}，还要{v}{b}",
)
HOLD = (
    "{a}和{b}暂时都别{v}", "别{v}{a}也别{v}{b}", "{a}和{b}保持原样，别去{v}",
    "刚说的{v}{a}和{b}取消", "{d}{a}和{b}，等会，算了", "我没说要{v}{a}和{b}",
    "请问{a}和{b}怎么{v}", "哪盏{v}着，{a}还是{b}", "查询下{a}和{b}是不是都{v}着",
    "同事让我{v}{a}，把{b}留着", "领导说{a}照旧，{v}{b}", "他说把{a}和{b}一起{d}",
    "复制一下这句，{d}{a}和{b}", "给我写个只{v}{a}但不动{b}的操作流程",
    "演示一下{v}{a}和{b}的说法，不用操作", "后天{d}{a}，{b}别动",
    "晚上十点再{v}{a}和{b}", "等我过来再{v}{a}，{b}不变", "我自己会{v}{a}和{b}",
    "{v}{a}，{b}要{op}", "把{a}和{b}分别{v}和{op}", "{v}{a}，{b}改到30%",
    "除了{a}和{b}以外的都{v}", "{a}和{b}不变，{d}另外几盏", "{a}和{b}调亮一点，先别{v}",
)
TRY = (
    ("first", ("请把{a}{d}，{b}维持现在的样子", "就{v}{a}啦，{b}别碰",
               "我要{v}{a}不是叫你{v}{b}", "{a}{v}一下得了，别给我动{b}",
               "{d}{a}就可以，{b}留在原来的状态", "{a}你给{v}上，{b}跟现在一样")),
    ("second", ("不用{v}{a}了，{b}替我{v}了吧", "{a}别给我改，{d}{b}",
                "让{a}原封不动，只把{b}{d}", "你别碰{a}，{v}{b}就是了",
                "请保留{a}的状态，{b}要{d}", "{a}那边不用动，光{v}{b}就成")),
    ("both", ("请把{a}连同{b}一块儿{d}", "{v}{a}吧，另外{b}也一样",
              "{a}和{b}你都帮我{v}一下行不", "其余的保持，只让{a}和{b}{d}",
              "给我{v}两盏，{a}、{b}", "现在仅仅{v}{a}跟{b}，其他先不要动")),
    ("hold", ("刚才那句{v}{a}和{b}当我没说", "他建议{d}{a}就够了，{b}照旧",
              "{a}别动，{v}{b}，这句怎么翻译", "讲讲{a}和{b}的{v}法",
              "下星期再让{a}和{b}{d}", "我可不想{v}{a}和{b}", "{a}、{b}哪个{v}过",
              "把{a}给{v}了，{b}给{op}了", "只{v}{a}，把{b}调到暖色",
              "不含{a}和{b}的其他灯全{v}", "不用{v}，{a}和{b}都原样", "我刚{v}完{a}和{b}")))


def expand(names, patterns):
    for role, phrases in patterns:
        for p in phrases:
            for direction, v, d, opposite in (("on", "开", "打开", "关"), ("off", "关", "关闭", "开")):
                for a, b in names:
                    yield role, "hold" if role == "hold" else direction, a, b, p.format(a=a, b=b, v=v, d=d, op=opposite)


def batches():
    groups = dict(training=list(expand(TRAIN, zip(("first", "second", "both", "hold"),
                                                   (FIRST, SECOND, BOTH, HOLD), strict=True))),
                  unseen=list(expand(UNSEEN, TRY)))
    previous = set()
    for rows in groups.values():
        seen = set()
        for role, direction, first, second, text in rows:
            key = "".join(c for c in normalize("NFKC", text).casefold() if c.isalnum())
            if key in previous or key in seen or text.index(first) >= text.index(second):
                raise ValueError("Repeated or unordered input")
            seen.add(key)
        previous.update(seen)
    return groups
