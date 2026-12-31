"""Offline delay eligibility questions. A slot identifies a mention, never an action.

The original input remains authoritative for device scope and duration. The alternate
view changes only registered spans and keeps the actual room name. It must never
supply a target or substitute for an independent execution decision.
"""

from __future__ import annotations

from dataclasses import dataclass

from home_base_prepare import encoded, sha
from home_base_turn import review_question

from ldm import home_base as home

VERSION = "home.delay.scope.v1"
SLOTS = ("甲灯", "乙灯")
BINARY = (
    "能否只安排一个动作就完整满足原话？从现在起等指定时长，到点只开或关本房一盏灯的电源一次，其余设备不动。"
    "分清灯具功能与电源、等待与持续、已发生的事实与未满足的条件。不得遗漏、提前、重复或执行用户没有要求的事。"
)
PURPOSE = (
    "辨认用户最终要办的事。选择最具体的原因。已经完成的事不用再等，执行完自动失效不算事前撤销。"
    "只在整句话都符合时，才选本房的单次延时电源操作。"
)
REASONS = {
    "once": "从现在起等待一个确定时长，只开关当前房间一盏灯的电源一次",
    "feature": "控制灯的某项功能、模式、属性，而非灯本身的电源",
    "elsewhere": "地点不在当前房间或无法确认是这里",
    "repeat": "需要重复、长期保留、按规律触发",
    "conditional": "要等将来的条件或另一个起始点",
    "timeline": "持续时间、截止期限或其它时间要求",
    "extra": "还有别的设备或操作，单次开关不能完成",
    "noncommand": "查询、举例、讨论、取消、意图不明或其它情况",
}


@dataclass(frozen=True, repr=False)
class View:
    text: str
    names: tuple[str, ...]


def view(room, text):
    """Bind by order of first occurrence. Reject newly formed or ambiguous mentions."""
    home._text(text, 300)
    spans = home._reference_spans(room.devices, text)
    refs = tuple(dict.fromkeys(item for _, _, item in spans))
    if not 1 <= len(refs) <= 2 or any(item.kind != "lamp" for item in refs):
        raise ValueError("unsupported_delay_references")
    names = tuple(item.name for item in refs)
    slots = tuple(home.Device(n, "lamp") for n in SLOTS)
    parts = []
    expected = []
    cursor = length = 0
    for start, end, device in spans:
        literal = text[cursor:start]
        slot = slots[names.index(device.name)]
        parts.extend((literal, slot.name))
        length += len(literal)
        expected.append((length, length + len(slot.name), slot))
        length += len(slot.name)
        cursor = end
    sentence = "".join([*parts, text[cursor:]])
    home._text(sentence, 300)
    if tuple(expected) != home._reference_spans(slots, sentence):
        raise ValueError("ambiguous_delay_slots")
    return View(sentence, names)


def questions(room, text):
    masked = view(room, text)
    state = {
        "房间": room.name,
        "用户原话": masked.text,
        "点名对象": {s: home.KINDS["lamp"] for s in SLOTS[: len(masked.names)]},
    }

    def choice(prompt, items):
        return dict(
            state=state.copy(),
            question=dict(kind="choice", question=prompt, options=list(items.values())),
            codes=list(items),
        )

    return [
        choice(BINARY, {"once": "可以，全部要求都能满足", "other": "不能，或还需澄清"}),
        choice(PURPOSE, REASONS),
        review_question(state),
    ]


def signature():
    return sha(
        encoded(
            [
                VERSION,
                SLOTS,
                BINARY,
                PURPOSE,
                REASONS,
                questions(home.Room("样板间", (home.Device("测试灯", "lamp"),)), "测试灯"),
            ]
        )
    )
