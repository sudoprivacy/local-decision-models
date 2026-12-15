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
