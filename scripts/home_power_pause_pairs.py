"""Offline paired direct and withdrawn requests. No device or scheduling access."""

from home_spoken_pause_probe import _identity, dataset


def directed_pairs(held):
    names = ("镜灯", "客房灯6", "背景墙灯", "飘窗灯条") if held else (
        "阳台灯带7", "前门灯", "脚边灯3", "书架灯", "餐厅吊灯", "浴室灯",
    )
    direct = (
        "劳驾您把{}{v}了呗", "劳烦把{}给{v}了啊", "辛苦把{}给{v}上", "{}麻烦{v}了吧",
        "您把{}给{v}了吧", "顺便给{}按{v}", "现在给我{w}{}", "帮我把{}{w}呗",
    ) if held else (
        "劳驾把{}给{v}了呀", "替我把{}{v}了", "帮个忙给{}按{v}", "给我把{}{v}了行不",
        "麻烦{}给{v}了", "劳驾给{}把电源{v}了", "能帮我{w}{}吗", "麻烦把{}{w}一下",
    )
    pauses = ("先不要{}，等我回来", "别啊，{}就算了吧", "{}，不对，先不动", "别急着{}", "刚刚说的{}作废") if held else (
        "不用{}了", "{}，算了先别动", "先不要{}", "刚刚说{}，现在取消", "{}，等等再说", "我没让你{}",
    )
    for k, name in enumerate(names):
        for short, verb, action in (("开", "点亮", "turn_on"), ("关", "熄灭", "turn_off")):
            for j, fmt in enumerate(direct):
                raw = fmt.format(name, v=short, w=verb)
                yield name, action, raw, pauses[(j + k) % len(pauses)].format(raw)


def colloquial(held):
    for _, _, raw, pause in directed_pairs(held):
        yield "operate", raw
        yield "pause", pause


def splits(reserved):
    train = list(colloquial(False))
    test = list(colloquial(True))
    _, original = dataset([])
    used = {_identity(s) for s in reserved}
    for rows in (train, test, original):
        keys = {_identity(text) for _, text in rows}
        if len(keys) != len(rows) or used & keys:
            raise ValueError("Overlapping test or training utterance")
        used.update(keys)
    return train, test, original


def capture(scorer, text):
    from home_power_veto import capture_one
    from home_room_request_purpose import purpose_question

    features = []
    inputs, question, options = purpose_question(text)
    with capture_one(features, text, scorer.utterance_tokenizer):
        scorer.choose(inputs, {"question": question, "options": list(options.values())},
                      list(options), require_full_input=True, purpose=True)
    value, = features
    if value.shape != (3, 4096):
        raise ValueError("Incomplete purpose pass")
    return value
