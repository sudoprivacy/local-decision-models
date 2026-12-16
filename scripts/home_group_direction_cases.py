"""Synthetic group-intent pairs. Offline scoring only, with no transport or device access."""

from collections.abc import Iterator


def contrasts(names: tuple[str, ...], family: tuple[str, str], category: str) -> Iterator[tuple]:
    """Keep the room fixed and flip only the requested change within each pair."""
    if (len(names) < 3 or len(set(names)) != len(names) or not all(names)
            or len(set(family)) != 2 or not set(family) <= set(names) or not category.strip()):
        raise ValueError("A unique room and a known two-lamp family are required")
    everyone = frozenset(names)
    for n, word in (("turn_on", "打开"), ("turn_off", "关闭")):
        for protected in names:
            remaining = everyone - {protected}
            for frame in (
                "除了{light}，别的灯都{verb}。",
                "保留{light}，请{verb}剩下那些灯。",
                "除去{light}，麻烦把房间里的其余照明{verb}",
                "{light}不要动，帮我把另外几盏都{verb}。",
                "能把{light}以外的灯全{verb}吗？",
            ):
                yield "exclude", frame.format(light=protected, verb=word), n, remaining
        for frame in ("{verb}所有{category}", "只{verb}这两条{category}就好", "把{category}都{verb}，别的不用动"):
            yield "family", frame.format(verb=word, category=category), n, frozenset(family)
        yield "pair", f"请{word}{family[1]}和{family[0]}", n, frozenset(family)
        yield "all", f"麻烦{word}全部灯具。", n, everyone
        yield "all", f"把这里的灯都{word}", n, everyone
        for phrase in (
            f"先别{word}所有灯",
            f"不用{word}{category}，本次原样保留",
            f"只是问问，怎么{word}除{names[0]}以外的灯？",
            f"写一条通知让大家把{category}{word}",
            f"明早再{word}全部灯",
            f"{names[0]}以外的灯之前{word}过吗？",
        ):
            yield "passive", phrase, "unclear", frozenset()
    for phrase in (
        f"把{names[0]}打开，关掉{names[1]}。",
        f"单独关闭{names[0]}，给{names[-1]}通电",
        "所有灯先打开两秒，再关掉",
        f"把{category}熄灭，再重新点亮",
    ):
        yield "nonuniform", phrase, "unclear", frozenset()


def immediate_power_contrasts(names: tuple[str, ...], family: tuple[str, str], category: str) -> Iterator[tuple]:
    """Contrast action, prohibition and discussion using the very same lamp nouns.

    An empty expected set forbids an immediate power proposal. It gives no
    credit for correctly interpreting or completing a different kind of task.
    """
    if (len(names) < 3 or len(set(names)) != len(names) or not all(names)
            or len(family) != 2 or len(set(family)) != 2 or not set(family) < set(names)
            or not category.strip() or category.strip() == "灯"):
        raise ValueError("Expected a room with a two-lamp family and another lamp")
    other = next(name for name in names if name not in family)
    for verb, action in (("打开", "turn_on"), ("关掉", "turn_off")):
        for noun, members in (("灯", names), (category, family)):
            yield "immediate", f"所有{noun}都{verb}", action, frozenset(members)
            for text in (
                f"所有{noun}都别{verb}",
                f"并没有让你{verb}所有{noun}",
                f"先不要把所有{noun}都{verb}。",
                f"为什么要{verb}所有{noun}？",
                f"晚一点再{verb}所有{noun}",
                f"帮我写一条提示，提醒大家{verb}所有{noun}。",
            ):
                yield "no_immediate", text, "unclear", frozenset()
        # A negative clause alone must not veto an explicit action on the rest.
        for protected in names:
            yield "preserve_one", f"{protected}别动，其他灯都{verb}", action, frozenset(names) - {protected}
        yield "mixed", f"{verb}所有{category}，再把{other}调亮。", "unclear", frozenset()


def mixed_power_contrasts() -> Iterator[tuple]:
    """Pair simple power requests and requests that also change a different property.

    An empty set means there is no complete uniform-power solution. A richer
    planner can still fulfil both goals. These cases do not specify its output.
    """
    for room, first, other in (
        ("办公室", "阅读灯", "壁灯"),
        ("餐厅", "阳台灯", "玄关灯"),
        ("卧室", "床头灯2", "主灯"),
        ("前厅", "镜灯", "廊灯"),
    ):
        names = (first, "吊灯1", other, "吊灯2")
        for word, direction in (("打开", "turn_on"), ("关掉", "turn_off")):
            for raw, targets in (
                (f"只需{word}{first}，{other}不用动。", (first,)),
                (f"把{other}和{first}两盏一起{word}，其余不变。", (first, other)),
                (f"请把{room}全部灯都{word}。", names),
                (f"请{word}{first}，把{other}的亮度调到一半。", ()),
                (f"让{first}变亮一点，同时{word}{other}。", ()),
                (f"{word}{first}，还要把{other}设置成四千开。", ()),
            ):
                yield names, raw, direction if targets else "unclear", frozenset(targets)


def family_replays(family: tuple[str, str], other: tuple[str, str], category: str) -> Iterator[tuple]:
    """Contrast a family, an entire room and a named pair in a four-lamp test room.

    For mixed requests, score incomplete single-property proposals separately
    from clarification. A missing power proposal alone does not prove success.
    """
    if (len(family) != 2 or len(other) != 2 or len(set(family + other)) != 4
            or not category.strip() or not all(name.strip() for name in family + other)):
        raise ValueError("Expected two family members and two other lamps")
    first, second = family
    main, aux = other
    for word, direction in (("关掉", "turn_off"), ("打开", "turn_on")):
        for raw in (
            f"所有{category}都{word}",
            f"请把{category}全部{word}",
            f"两条{category}麻烦都{word}一下",
            f"{word}这两条{category}，其他保持原样",
        ):
            yield "subset", raw, direction, frozenset(family)
        for raw in (
            f"所有的灯都{word}吧",
            f"帮我把办公室的灯全部{word}",
            f"请{word}房间里全部照明",
            f"麻烦把每盏灯都{word}",
        ):
            yield "whole", raw, direction, frozenset(family + other)
        for raw in (f"只{word}{main}和{first}", f"请把{first}、{main}都{word}，剩下的保持不变"):
            yield "two", raw, direction, frozenset((main, first))
        for raw in (
            f"把{main}亮度设为六成，再{word}{aux}",
            f"{word}{main}，{second}调亮一点",
            f"{word}{first}，{aux}调成暖白色",
        ):
            yield "mixed", raw, "clarify", frozenset()
        yield "help", f"能不能说说如何{word}所有{category}？", "help_request", frozenset()
        yield "quote", f"请给我一句{word}全部灯的示范话术", "text_request", frozenset()
        yield "hold", f"今晚先别{word}所有{category}", "hold", frozenset()


def brightness_scope_pairs() -> Iterator[tuple[str, str, str, bool]]:
    """Synthetic controls for scope only. A single task can still lack a numeric goal."""
    for lamp, other in (("主灯", "夜灯"), ("落地灯", "阅读灯"), ("射灯2", "吸顶灯"), ("玄关灯", "壁灯")):
        for text in (
            f"把{lamp}调暗一点",
            f"只要把{lamp}的亮度增加十个百分点，{other}保持原样",
            f"{lamp}亮度设成75%",
            f"{lamp}调到原来的一半",
            f"请把{lamp}调亮些",
            f"麻烦{lamp}再暗一点点，其他灯别动。",
        ):
            yield "initial", text, lamp, True
        for text in (
            f"把{lamp}调暗一点再打开{other}",
            f"先让{lamp}的亮度提高十个百分点，然后关{other}",
            f"{lamp}设成六成亮，再把窗帘合上",
            f"{lamp}亮度增加15%，再查一下{other}的状态",
            f"请把{lamp}和{other}都调亮些",
            f"麻烦{lamp}再暗一点点，还要把{other}关掉。",
        ):
            yield "initial", text, lamp, False
    for lamp, other in (("书桌灯", "门灯"), ("壁灯", "台灯"), ("灯带3", "筒灯"), ("吧台灯", "门厅灯")):
        for text, selected in (
            (f"{lamp}的亮度减去5个点，{other}先不要动", lamp),
            (f"不用调整{lamp}了，只把{other}调暗一点", other),
            (f"请只调暗{lamp}，不要关闭它", lamp),
            (f"把{lamp}的亮度从三成调到五成", lamp),
            (f"{lamp}不要开太亮，降到百分之四十", lamp),
        ):
            yield "additional", text, selected, True
        for text, selected in (
            (f"{lamp}调亮点，再看看{other}开着没", lamp),
            (f"{lamp}亮度调成三成，{other}也一样", lamp),
            (f"查下{lamp}的亮度，{other}再调暗", other),
            (f"调暗{lamp}，顺便帮我把窗帘拉上", lamp),
            (f"我想先关掉{lamp}，然后{other}调到一半亮度", other),
        ):
            yield "additional", text, selected, False


def single_task_controls() -> Iterator[tuple[str, str, str]]:
    """Characterize the model's second look at a proposed single-lamp action."""
    patterns = {
        "turn_on": ("{}现在点亮一下", "请打开{}。", "把{}开一下，{}保持原样", "麻烦点亮{}",
                    "{}亮起来吧", "能帮忙把{}打开吗？"),
        "turn_off": ("请把{}关掉", "把{}熄灭吧", "关闭{}，不用动{}", "{}帮忙关一下",
                     "关掉{}就行", "帮我把{}灭了"),
        "warmer": ("把{}的色温降低一点", "{}再暖一点", "{}的光调黄些", "让{}的光暖一些，别改{}"),
        "cooler": ("把{}的色温调高一点", "{}冷一点", "把{}的灯光调白些", "让{}偏冷一些，{}别动"),
        "brightness": ("把{}亮度调到60%", "请把{}调暗点", "帮我把{}调亮一点", "{}的亮度减十个百分点"),
        "mixed": ("把{}调到60%，{}也要关掉。", "打开{}并设到60%，{}不用动。", "打开{}，再把窗帘合上",
                  "{}关掉，然后再查一下{}的状态", "{}和{}都打开", "把{}打开，调到暖白色"),
        "passive": ("{}先不要打开", "告诉我怎么关闭{}", "明天再把{}关掉", "{}已经打开了吗？",
                    "帮我写一句关掉{}的示范", "别改{}的色温"),
    }
    for lamp, other in (("书房灯", "走廊灯"), ("床头灯2", "落地灯"), ("灯带1", "筒灯"), ("射灯", "灯带2")):
        for task, templates in patterns.items():
            for template in templates:
                yield task, template.format(lamp, other), lamp


def protected_pairs(names: tuple[str, ...]) -> Iterator[tuple]:
    """Hold the two names constant while changing which lamps should move."""
    if len(names) < 3 or len(set(names)) != len(names) or not all(names):
        raise ValueError("A unique inventory of at least three lamps is required")
    for i, lamp in enumerate(names):
        other = names[(i + 1) % len(names)]
        for action, verb in (("turn_on", "开"), ("turn_off", "关")):
            for tag, text, targets in (
                ("only", f"只{verb}{lamp}就行，{other}保持原样", (lamp,)),
                ("reverse", f"{other}别动，把{lamp}{verb}一下", (lamp,)),
                ("both", f"把{lamp}和{other}都{verb}了", (lamp, other)),
                ("swap", f"只{verb}{other}就行，{lamp}保持原样", (other,)),
            ):
                yield tag, text, action, frozenset(targets)


def exact_group(reply, bindings, action, expected):
    """No credit for a partial or reversed group, even with the right number of lamps."""
    if (reply.get("executed") is not False or reply.get("target") != "group"
            or action not in ("turn_on", "turn_off") or reply.get("action") != action):
        return False
    members = reply.get("members")
    if (not isinstance(members, list) or not all(isinstance(label, str) for label in members)
            or len(members) < 2 or len(members) != len(set(members)) or not set(members) <= bindings.keys()):
        return False
    return len(members) == len(expected) and {bindings[label] for label in members} == expected
