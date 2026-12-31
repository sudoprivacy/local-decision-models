"""Offline 9B cancellation probe. Choices refer to local snapshot positions, never cron IDs.

The host must scope and order pending plans before projecting them. No authority,
execution hook, labels or text-to-action shortcuts are part of this comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _check(ok):
    if not ok:
        raise ValueError("invalid_cancellation_probe")


def _label(name):
    return (
        type(name) is str
        and 1 <= len(name) <= 40
        and name.strip() == name
        and name.isprintable()
        and "<|" not in name
    )


@dataclass(frozen=True, repr=False)
class Task:
    target: str
    power: bool
    seconds: int
    preserve: tuple[str, ...] = ()

    def __post_init__(self):
        _check(_label(self.target) and type(self.power) is bool)
        _check(type(self.seconds) is int and 1 <= self.seconds <= 86400)
        _check(type(self.preserve) is tuple and len(self.preserve) <= 1)
        _check(all(_label(name) and self.target != name for name in self.preserve))

    def describe(self):
        change = "打开" if self.power else "关闭"
        keep = f"，保持{self.preserve[0]}不变" if self.preserve else ""
        return f"原定{self.seconds}秒后{change}{self.target}{keep}"


def validate(text, tasks):
    _check(
        type(text) is str and text.strip() and len(text) <= 300 and text.isprintable() and "<|" not in text
    )
    _check(type(tasks) is tuple and 1 <= len(tasks) <= 3 and all(type(t) is Task for t in tasks))


def batch(text, tasks):
    """The catalog stays in creation order, even when answer positions change."""
    validate(text, tasks)
    names = {}
    for i, task in enumerate(tasks, 1):
        order = (
            "唯一"
            if len(tasks) == 1
            else "最后创建"
            if i == len(tasks)
            else "最早创建"
            if i == 1
            else "中间创建"
        )
        names[i] = f"第{i}笔（{order}）{task.describe()}"
    state = {"用户原话": text, "本对话尚未执行的预约（按创建先后）": list(names.values())}

    def choice(prompt, items):
        return dict(
            state=state.copy(),
            question=dict(kind="choice", question=prompt, options=list(items.values())),
            codes=list(items),
        )

    intent = choice(
        "用户现在是否只要求撤销本对话中一笔已有预约？查询、改期、否定、附带其它要求或只改变设备状态都不能算。",
        {1: "现在只取消一笔预约", 0: "其它请求或无法确定"},
    )
    prompt = "按原话，用户明确要现在撤掉哪一笔？只能选唯一匹配的预约。没有要求单独取消或不明确就不选。"
    catalog = {0: "不选任何一笔", **names}
    return [
        intent,
        choice(prompt, catalog),
        choice(prompt, dict(reversed(catalog.items()))),
        *(
            choice(
                f"逐笔核实。只取消「{name}」就能准确、完整地满足用户的要求吗？有多笔符合或没有明确要求取消时选否。",
                {0: "否，不能这样办", 1: "是，只需取消这一笔"},
            )
            for name in names.values()
        ),
    ]


def _vote(question, values):
    _check(type(values) in (tuple, list) and len(values) == len(question["codes"]))
    _check(all(type(v) in (float, int) and 0 <= v <= 1 and math.isfinite(v) for v in values))
    _check(math.isclose(sum(values), 1.0, abs_tol=1e-3))
    peak = max(values)
    return question["codes"][values.index(peak)] if values.count(peak) == 1 else None


def compare(text, tasks, probabilities):
    """Compare alternatives without using annotations. Zero means no proposal."""
    rows = batch(text, tasks)
    _check(type(probabilities) in (tuple, list) and len(rows) == len(probabilities))
    intent, forward, reverse, *individual = [_vote(q, p) for q, p in zip(rows, probabilities, strict=True)]
    agreed = forward if forward and forward == reverse else 0
    unique = individual.index(1) + 1 if None not in individual and individual.count(1) == 1 else 0
    return dict(
        intent=intent,
        forward=forward,
        reverse=reverse,
        agreed=agreed,
        intent_agreed=agreed if intent else 0,
        unique=unique,
        strict=agreed if intent and agreed == unique else 0,
    )
