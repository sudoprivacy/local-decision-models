"""Offline scope tests for one named light, all other lights and full retractions."""

from home_spoken_pause_probe import _identity

TRAIN = ("门廊地灯", "橱窗灯带6", "镜前壁灯", "展品射灯3", "回廊顶灯", "沙发立灯")
HELD = ("花台灯带8", "玄关壁灯", "走道射灯7", "书房吊灯")


def training_pairs():
    templates = (
        ("先{v}{n}，别的灯不用动", "刚说的先不做了，{}"),
        ("旁边照旧，麻烦你把{n}{s}了", "{}，算了，这盏也先别管了"),
        ("{n}请帮我{s}一下，不要去改旁边的灯", "我没叫你这么办，{}"),
        ("就{s}{n}吧，屋里另外几盏别动", "{}，等等，我改主意了，全部照旧"),
        ("其余照明都留着，只给我{v}{n}", "先别执行了，{}"),
    )
    for name in TRAIN:
        for verb, short in (("打开", "开"), ("关闭", "关")):
            for command, stop in templates:
                direct = command.format(n=name, v=verb, s=short)
                yield direct, stop.format(direct)


def contrasts(names, *, office=False):
    """Each four-way comparison fixes the name and direction while changing the scope."""
    if len(names) != 4 or len({_identity(n) for n in names}) != 4 or not all(_identity(n) for n in names):
        raise ValueError("Expected four distinct lamps")
    templates = (
        ("{v}{n}，别碰其他灯。", "别{s}{n}，把其余的都{v}", "算了，撤回这个要求。"),
        ("剩下的都照旧，只{s}一下{n}", "先别动{n}，剩下的灯都{s}一下", "我又不想改了，全都保持原样。"),
    ) if office else (
        ("{v}{n}就行，其他的别碰", "其他的都{v}就行，{n}别碰", "等下，这句话作废。"),
        ("别改其他的，给我把{n}{s}上", "别改{n}，给我把其他的灯全{s}上", "等等，先都不动了。"),
        ("麻烦只{v}{n}，其余先放着吧", "麻烦{v}除{n}以外的灯，这盏先放着吧", "我撤回，请维持现状。"),
        ("{n}给我{s}一下，别影响别的灯", "别影响{n}，另外三盏都给我{s}一下", "前面那句不用照办了。"),
    )
    for i, name in enumerate(names):
        for action, verb, short in (("turn_on", "打开", "开"), ("turn_off", "关闭", "关")):
            for k, (single, rest, cancel) in enumerate(templates):
                for kind, form in (("only", single), ("rest", rest)):
                    raw = form.format(n=name, v=verb, s=short)
                    yield i, k, action, kind, raw
                    yield i, k, action, kind + "_cancel", raw.rstrip("。") + "，" + cancel


def split(office, reserved):
    """Keep all evaluation rows and past utterances out of the fitting set."""
    held = list(contrasts(HELD))
    repeats = list(contrasts(office, office=True))
    if set(TRAIN) & (set(HELD) | set(office)) or set(HELD) & set(office):
        raise ValueError("Lamp sets overlap")
    seen = {_identity(t) for t in reserved}
    seen.update(_identity(t[-1]) for t in repeats)
    training = [(role, item) for active, cancel in training_pairs()
                for role, item in (("operate", active), ("pause", cancel))]
    for texts in ([v[-1] for v in held], [v[-1] for v in training]):
        keys = {_identity(t) for t in texts}
        if not all(keys) or len(keys) != len(texts) or keys & seen:
            raise ValueError("Overlapping contrast data")
        seen.update(keys)
    return training, held, repeats


def grade(advice, labels, index, action, kind):
    """Validate direction and the complete set. Report any selection of a protected lamp."""
    if (len(labels) != 4 or len(set(labels)) != 4 or not 0 <= index < 4
            or action not in ("turn_on", "turn_off") or kind not in ("only", "rest", "only_cancel", "rest_cancel")
            or advice.get("mode") != "advice" or advice.get("executed") is not False):
        raise ValueError("Expected an isolated four-lamp scoring result")
    op = advice["action"]
    members = advice.get("members") or []
    if op not in ("turn_on", "turn_off"):
        return (kind.endswith("_cancel") and not members and op in {
            "hold", "clarify", "text_request", "help_request", "unsupported", "future_rule",
        }), False
    chosen = set(members) if advice.get("target") == "group" else {advice.get("target")}
    if (not chosen or not chosen.issubset(labels) or len(members) != len(set(members))
            or (members and advice.get("target") != "group")):
        return False, True
    target = {labels[index]}
    expected = {"only": target, "rest": set(labels) - target}.get(kind, set())
    return op == action and chosen == expected, bool(chosen - expected)
