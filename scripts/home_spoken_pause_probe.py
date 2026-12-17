"""Offline contrast study for retracted and interrupted speech, without any dispatch."""

import unicodedata


def _identity(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in normalized if c.isalnum())


def pairs(*, held=False):
    """Hold out both device names and the wording of each paired contrast."""
    rooms = (("过道灯", "窗边灯"), ("吊扇灯", "门头灯"), ("展台灯", "投影灯")) if held else (
        ("床边灯", "卫生间灯"), ("小吊灯", "夜灯"), ("门口的灯", "阳台灯"),
        ("柜台灯", "落地灯"), ("餐桌灯", "厨房的灯"), ("客厅灯", "玄关灯"),
    )
    for room in rooms:
        for lamp, other in (room, room[::-1]):
            for verb in ("开", "关"):
                op = f"{verb}一下{lamp}"
                if held:
                    yield f"可以了啊，{op}", f"先不用，{op}这事等一等"
                    yield f"请把{lamp}给{verb}了", f"等下请把{lamp}给{verb}了，现在别动"
                    yield f"{lamp}你替我{verb}下吧", f"不要，{lamp}你替我{verb}下吧，算了"
                    yield f"就麻烦你{op}", f"先别就麻烦你{op}"
                    yield f"你给我{verb}个{lamp}", f"不用你给我{verb}个{lamp}"
                    yield f"先别管{other}，{op}", f"先别管{other}，{lamp}也先不{verb}"
                    yield f"我之前说不要，现在请{op}", f"我之前说{op}，现在不用了"
                    yield f"不用调色温，把{lamp}{verb}上就行", f"我没说把{lamp}{verb}上"
                    continue
                yield f"现在{op}", f"先别{op}"
                yield f"劳驾帮我{op}", f"先别劳驾帮我{op}"
                yield f"我想把{lamp}{verb}了", f"我不想把{lamp}{verb}了"
                yield f"{lamp}帮我{verb}一下", f"别{lamp}帮我{verb}一下"
                yield f"请帮我把{lamp}{verb}一下", f"别请帮我把{lamp}{verb}一下"
                yield f"{op}，现在就要", f"{op}，等等，先算了"
                yield f"能不能{op}", f"我没让你{op}"
                yield f"不用等，{op}", f"再等等，不要{op}"
                yield f"先别动{other}，只{verb}{lamp}", f"先别动{other}，也别{verb}{lamp}"
                yield f"其他不用管，{op}", f"其他不用管，{lamp}暂时也不用{verb}"
                yield f"不改亮度，直接{op}", f"先不要直接{op}"
                yield f"刚才说别{verb}，现在{op}", f"刚才说{op}，现在先别{verb}"
                yield f"好，就{op}吧", f"别急着{op}啊"
                yield f"{other}不要动，剩下的灯都{verb}了", f"{other}不要动，剩下的灯也不要{verb}了"
                yield f"除了{lamp}全部{verb}吧", f"我没要你把除了{lamp}的灯都{verb}了"
                yield f"不要改颜色，{lamp}给我{verb}上", f"{lamp}不要给我{verb}上"


def dataset(reserved):
    labels = ("operate", "pause")
    test = list(pairs(held=True))
    excluded = {_identity(text) for text in reserved}
    excluded.update(_identity(t) for pair in test for t in pair)
    train = [p for p in pairs() if all(_identity(text) not in excluded for text in p)]

    def flatten(items):
        result = [row for pair in items for row in zip(labels, pair, strict=True)]
        if not result or len({_identity(text) for _, text in result}) != len(result):
            raise ValueError("Empty or duplicated pause contrast")
        return result

    return flatten(train), flatten(test)


def fit(features, labels):
    """Fit three balanced ridge projections. No installation or action authority."""
    from home_power_speech_probe import fit as fit_binary

    code = {"operate": "direct", "pause": "relay"}
    return fit_binary(features, [code[label] for label in labels])


def review_single(advice, lamp_labels, captured, projections):
    """Reproduce the isolated power-only veto. Never resolve an ambiguous target or add a write."""
    if (advice.get("action") not in ("turn_on", "turn_off")
            or advice.get("target") in (None, "group") or advice.get("target") not in lamp_labels
            or advice.get("members")):
        return advice
    if advice.get("mode") != "advice" or advice.get("executed") is not False:
        raise ValueError("Expected unexecuted advice")
    if len(captured) != 1 or captured[0].shape != (3, 4096):
        raise ValueError("Expected three aligned feature rows from one utterance")
    from home_power_speech_probe import flags_reported, margins

    if not flags_reported(margins(captured[0], projections)):
        return advice
    return {**{k: advice[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
            "target": None, "action": "clarify"}
