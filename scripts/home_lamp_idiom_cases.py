"""Synthetic contrast pairs for power, lamp features and multiple adjustments.

These templates generate training and evaluation data only. No utterance is
matched to a template at inference time.
"""

from unicodedata import normalize


def contrasts(held):
    if held:
        names = ("前厅灯条3", "展柜灯", "化妆镜灯")
        features = ("触摸提示音", "氛围特效", "夜间定时")
        forms = ("麻烦给我把{lamp}给{verb}吧", "可以把{lamp}{verb}吗", "{lamp}帮我{verb}哦", "先{verb}{lamp}呗")
        extra = ("，顺便调到三成亮", "，还要把卧室风扇关了", "，离开前再开过道灯")
    else:
        names = ("走廊灯7", "阅读灯", "橱柜灯", "桌灯", "夜灯", "壁灯3")
        features = ("音乐律动", "提示灯", "感应", "定时", "闹钟", "灯效")
        forms = ("给我把{lamp}{verb}吧", "劳烦把{lamp}给{verb}", "{lamp}给我{verb}呗", "现在{verb}{lamp}吧")
        extra = ("，然后把亮度也调到一半", "，还有风扇也要关掉", "，再把窗帘拉上")
    pairs = (("点亮", "熄灭"), ("打开", "关掉"), ("开了", "关了"))
    for i, name in enumerate(names):
        for j, fmt in enumerate(forms):
            for k, verbs in enumerate(pairs):
                for direction, verb in zip(("on", "off"), verbs, strict=True):
                    idx = i + j + k
                    part = ("触摸键背光" if held else "状态指示灯") if k == 0 else features[idx % len(features)]
                    feature = name + "的" + part
                    direct = fmt.format(lamp=name, verb=verb)
                    yield name, direct, "power", direction
                    yield name, fmt.format(lamp=feature, verb=verb), "feature", direction
                    yield name, direct + extra[idx % len(extra)], "compound", direction


def disjoint(train, test, reserved=()):
    """Keep each normalized utterance unique and hold out entire lamp names."""
    seen = set()
    titles = []
    for subset in (train, test, reserved):
        titles.append(set())
        for name, raw, kind, direction in subset:
            key = "".join(normalize("NFKC", raw).casefold().split())
            if not key or key in seen or not name or raw.count(name) != 1:
                raise ValueError("Ambiguous or duplicate utterance")
            if kind not in ("power", "feature", "compound") or direction not in ("on", "off"):
                raise ValueError("Invalid synthetic label")
            seen.add(key)
            titles[-1].add(name)
    if not titles[0] or not titles[1] or titles[0] & (titles[1] | titles[2]):
        raise ValueError("Expected separate lamp names")


def extract(scorer, raw, name):
    """Use one normal, unmodified purpose pass. Collect both reviews' inputs."""
    from home_jev_choice_readout import purpose_collector
    from home_lamp_layer_review import capture_review
    from home_lamp_name_context import context
    from home_lamp_object_guard import capture_lamp_object
    from home_power_veto import capture_one
    from home_room_request_purpose import purpose_question

    tokenizer = scorer.utterance_tokenizer
    layers, features, mentions = [], [], []
    state, question, options = purpose_question(raw)
    with (
        capture_one(features, raw, tokenizer),
        capture_review(scorer.engine.model, layers, features, raw, tokenizer),
        capture_lamp_object(raw, tokenizer, mentions),
    ):
        vote, _ = scorer.choose(
            state, {"question": question, "options": list(options.values())}, list(options),
            require_full_input=True, purpose=True,
        )
    if len(layers) != 3 or len(mentions) != 1 or purpose_collector.get() is not None:
        raise ValueError("Incomplete or unclosed purpose capture")
    original, ranges, tokens = mentions[0]
    obj = context(raw, name, ranges, tokens)
    if original != raw or obj is None:
        raise ValueError("Failed to locate the unique target")
    return vote, [*layers, obj]
