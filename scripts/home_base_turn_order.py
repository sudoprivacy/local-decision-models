"""Offline prompt-order controls. These variants cannot supply a native review receipt."""

from collections import Counter

import home_base_native_turn as turn

_ABC = turn.LETTERS
_MODES = {"original": _ABC, "last": _ABC, "short": _ABC, "rotate": "CDEAB"}
_TASK = ("立即操作灯具", "转述或处理文字", "稍后或在指定条件下操作", "撤销整个要求", "其他或不确定")
_LAMP = ("打开该灯", "关闭该灯", "让该灯保持原状", "撤回了对该灯的要求", "其他或不确定")


def questions(room, text, mode):
    """Build the paired controls without the oracle, lamp state or other prompts."""
    names, prompts = turn.questions(room, text)
    if mode == "original":
        return prompts
    raw = turn.letter._json({"原话": text})
    if mode == "last":
        rows = []
        for system, user in prompts:
            body = user["content"]
            if not body.startswith(raw + "\n") or not body.endswith("\n答案"):
                raise ValueError("unexpected_turn_control_layout")
            question = body.removeprefix(raw + "\n").removesuffix("\n答案")
            rows.append([system, dict(role="user", content=question + "\n" + raw)])
        return rows
    letters = _MODES[mode]
    system = "你负责分析智能照明对话。根据说话人的最终要求做单项选择题，直接回复对应的大写字母。"

    def ask(key, values):
        opts = "\n".join(c + " " + values[letters.index(c)] for c in _ABC)
        return [
            dict(role="system", content=system),
            dict(role="user", content=key + "\n" + opts + "\n" + raw + "\n" + key),
        ]

    return [
        ask("说话人要求助手做什么？", _TASK),
        *(ask("说话人最终要求怎样处理「" + name + "」？", _LAMP) for name in names),
    ]


def _decode(room, text, mode, record):
    prompts = questions(room, text, mode)
    if type(record) is not dict or record.get("binding") != turn.letter.binding(prompts):
        raise ValueError("unbound_turn_control")
    choices = record.get("choices")
    if (
        type(choices) is not list
        or len(choices) != 3
        or any(c is not None and (type(c) is not str or c not in tuple(_ABC)) for c in choices)
    ):
        raise ValueError("invalid_turn_control")
    return tuple(
        None if c is None else labels[_MODES[mode].index(c)]
        for c, labels in zip(choices, (turn.TASKS, turn.ROLES, turn.ROLES), strict=True)
    )


def compare(room, text, direct, rotated):
    """Count different meanings separately from ties and other abstentions."""
    first = _decode(room, text, "short", direct)
    second = _decode(room, text, "rotate", rotated)
    counts = Counter()
    for a, b in zip(first, second, strict=True):
        if a is None or b is None:
            counts["both_unresolved" if a is b else "one_unresolved"] += 1
        else:
            counts["unchanged" if a == b else "changed"] += 1
    return counts
