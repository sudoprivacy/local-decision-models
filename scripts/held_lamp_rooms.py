"""Extra rooms and phrases reserved before fitting the next lamp classifiers."""

from prepare_power_polarity import direction


def fresh_rooms():
    rooms = [
        ("展板灯1", "展板灯2", "厅心吊灯", "墙角射灯"),
        ("桌边灯2", "横梁筒灯", "落地阅读灯", "桌边灯1"),
        ("吧台吊灯", "投影灯带1", "会客壁灯", "投影灯带2"),
        ("茶桌灯", "沙发灯", "天花灯3", "天花灯2", "天花灯1"),
    ]
    for names, stem in zip(rooms, ("展板灯", "桌边灯", "投影灯带", "天花灯"), strict=True):
        family = [n for n in names if n.startswith(stem)]
        a, b = [n for n in names if n not in family]
        c, d = family[:2]
        both = {a, b}
        for text, on, off in (
            (f"{stem}统统亮起来", family, ()),
            (f"麻烦只关掉{stem}这一组，剩下的照常。", (), family),
            (f"保留{a}现在这样，其他每盏都开起来。", set(names) - {a}, ()),
            (f"除去{b}，剩下的灯现在都熄掉。", (), set(names) - {b}),
            (f"开{a}、开{b}，到这就行", both, ()),
            (f"熄掉{b}跟{a}，其他的别调。", (), both),
            (f"把{a}关上，同时点亮{b}，剩下的不调。", [b], [a]),
            (f"先亮{a}，再把{b}熄了。", [a], [b]),
            (f"{c}要亮，{d}要灭。就改这两个。", [c], [d]),
            (f"{d}打开，{c}关掉，旁边的灯保持。", [d], [c]),
            ("把屋里所有照明设备都打开。", names, ()),
            ("让这屋里每一盏灯都熄掉。", (), names),
            (f"先别把{stem}全开了", (), ()),
            (f"{b}和{a}都别关，我只是看一下。", (), ()),
            (f"告诉我怎么才能只关闭{stem}。", (), ()),
            (f"把‘关{c}、开{d}’写成使用说明。", (), ()),
            (f"等明晚八点再开{a}和{b}。", (), ()),
            (f"{c}跟{d}目前是否都亮着？", (), ()),
            (f"如果有人进来，再打开{stem}。", (), ()),
            (f"{a}开{b}关，这个搭配先不要执行。", (), ()),
            (f"把{stem}都改到暖白色，不改变开关。", (), ()),
            (f"撤回那句让{a}和{b}一起开启的要求，不要动灯。", (), ()),
            (f"帮我查查全屋哪盏灯还没熄，尤其是{b}。", (), ()),
            (f"请翻译成英文：打开{a}、关闭{b}。", (), ()),
        ):
            assert set(on).isdisjoint(off)
            goals = "".join("+" if n in on else "-" if n in off else "." for n in names)
            yield {"text": text, "names": list(names), "suite": "fresh_r179",
                   "want": goals if direction(goals) != "hold" else None}
