"""Frozen single-light and scope controls for the retained-setting review."""

def cases(first, second):
    a, b = first, second
    return [
        ("retain", f"打开{a}，让它保持现在的色温。", a, True),
        ("retain", f"{a}开一下，冷暖照旧。", a, True),
        ("retain", f"请点亮{b}，亮度别改。", b, True),
        ("retain", f"把{b}关了，色温不用调。", b, False),
        ("retain", f"把{a}熄掉就行，亮度照原来的。", a, False),
        ("retain", f"光色保留原值，只要把{b}打开。", b, True),
        ("ordinary", f"打开{a}。", a, True),
        ("ordinary", f"请关掉{b}。", b, False),
        ("passive", f"怎么打开{a}又保持色温？", None, None),
        ("passive", f"先别打开{a}，亮度保持原样。", None, None),
        ("passive", f"明早再打开{b}，色温别改。", None, None),
        ("passive", f"把“打开{a}，保持色温”翻成英文。", None, None),
        ("passive", f"{b}是不是亮着，色温是多少？", None, None),
        ("passive", f"开灯的事先取消，{b}保持现状。", None, None),
        ("compound", f"打开{a}，顺便把色温设到2700K。", None, None),
        ("compound", f"打开{a}，把亮度调到50%。", None, None),
        ("compound", f"打开{a}和{b}，两盏色温都不要改。", None, None),
        ("compound", f"打开{a}，关掉{b}，保留两盏的亮度。", None, None),
        ("compound", f"打开{a}并闭合面板第一路，色温照旧。", None, None),
        ("passive", f"要是亮度不变，{a}以后能打开吗？", None, None),
    ]


def held_out(a, b):
    return [
        ("retain", f"{a}亮起来就行，原来的色温留着。", a, True),
        ("retain", f"把{b}的电源关掉，别碰光色。", b, False),
        ("retain", f"开的是{b}，亮度用原来的值。", b, True),
        ("retain", f"{a}先熄掉，原先设的亮度照旧。", a, False),
        ("ordinary", f"劳驾把{b}点亮。", b, True),
        ("ordinary", f"麻烦关一下{a}。", a, False),
        ("passive", f"不要关{b}，也别动色温。", None, None),
        ("passive", f"我刚才说的是不是“把{a}打开，亮度照旧”？", None, None),
        ("passive", f"等客人来了再打开{b}，冷暖照旧。", None, None),
        ("passive", f"给新人写一段如何开{a}而不改变亮度的说明。", None, None),
        ("compound", f"{a}开起来，冷暖照旧，同时请把{b}关了。", None, None),
        ("compound", f"点亮{b}，暖一点，亮度保持原样。", None, None),
        ("compound", f"打开{a}，色温不变，亮度只要一半。", None, None),
        ("compound", f"先开{a}，同时让面板第一路也闭合。", None, None),
    ]
