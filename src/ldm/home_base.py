"""Smart-home 1.0 decision interface. Local proposals only, never authorization.

All questions for one utterance are built before any inference. Discovery binds
names and numeric literals, never intent. Both the global and endpoint choices
must agree. No device IDs, account, gateway, or training answers reach the model.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

VERSION = "home.plan.v1"
KINDS = {
    "lamp": "灯",
    "curtain": "窗帘",
    "relay": "继电器",
    "panel": "开关面板",
    "sensor": "移动照度传感器",
    "scene": "已登记场景",
}
_ROUTES = {
    "one": "现在只改变一个设备或执行一个已登记场景",
    "pair": "现在并列改变两个设备",
    "read": "仅查询点名设备的实时信息",
    "mentor": "交给老师处理场景设计、未来安排、条件规则或复杂步骤",
    "stop": "不执行，含否定、引用、教程、地点不符、含义或能力不明确",
}
_ROOM_ROUTES = {
    "inventory": "查询本房间全部设备和状态",
    "all_on": "立即打开本房间所有灯，无例外",
    "all_off": "立即关闭本房间所有灯，无例外",
    "mentor": _ROUTES["mentor"],
    "stop": _ROUTES["stop"],
}
_INTENT = (
    "按完整原话选择这次任务。只数要改变的设备，不数要求保留的。额外设备、其他房间或目标不明不能部分执行。"
)
_ROLE = "只判断指定对象在整句话里的目标。是将来、否定、引用、其他房间或不能完整满足就选暂不处理。"
_UNIT = re.compile(r"(?<![\d.+\-−．])([0-9]{1,4})\s*(%|％|[kK]|开尔文)(?![0-9])")


def _text(s, limit):
    if type(s) is not str or not s.strip() or not s.isprintable() or len(s) > limit or "<|" in s:
        raise ValueError("invalid_text")


@dataclass(frozen=True)
class Device:
    name: str
    kind: str
    channels: tuple[int, ...] = ()

    def __post_init__(self):
        _text(self.name, 40)
        if self.name != self.name.strip() or self.kind not in KINDS or type(self.channels) is not tuple:
            raise ValueError("invalid_device")
        limit = {"relay": 2, "panel": 6}.get(self.kind, 0)
        if (
            any(type(c) is not int or not 1 <= c <= limit for c in self.channels)
            or tuple(sorted(set(self.channels))) != self.channels
        ):
            raise ValueError("invalid_channels")


@dataclass(frozen=True)
class Room:
    name: str
    devices: tuple[Device, ...]

    def __post_init__(self):
        _text(self.name, 40)
        if (
            type(self.devices) is not tuple
            or not 1 <= len(self.devices) <= 64
            or not all(type(d) is Device for d in self.devices)
        ):
            raise ValueError("invalid_room")
        if len({d.name for d in self.devices}) != len(self.devices):
            raise ValueError("ambiguous_name")


def _reference_spans(devices, text):
    """Ordered, non-overlapping name occurrences, including repeated references."""
    # Match registered names, not keywords. Never bind 灯带1 from 灯带10.
    hits = []
    for item in devices:
        suffix = r"(?!\d)" if item.name[-1].isdecimal() else ""
        for m in re.finditer(re.escape(item.name) + suffix, text):
            hits.append((m.start(), m.end(), item))
    chosen = []
    for start, end, device in sorted(hits, key=lambda h: (h[0], -h[1])):
        if chosen and start < chosen[-1][1]:
            if end > chosen[-1][1]:
                raise ValueError("overlapping_names")
            continue
        chosen.append((start, end, device))
    return tuple(chosen)


def _references(room, text):
    return tuple(dict.fromkeys(x[2] for x in _reference_spans(room.devices, text)))


def _choices(device, text):
    opts = {"status": "查询当前状态"}
    if device.kind == "sensor":
        opts.update(lux="查询照度", motion="查询是否检测到移动")
    elif device.kind == "scene":
        opts = {"run": "现在执行这个已登记场景"}
    elif device.kind in ("panel", "relay"):
        for c in device.channels:
            opts[f"close:{c}"] = f"闭合第{c}路触点"
            opts[f"open:{c}"] = f"断开第{c}路触点"
        opts.update(backlight_on="打开自身背光", backlight_off="关闭自身背光")
    else:
        if device.kind == "lamp":
            opts.update(on="打开电源", off="关闭电源")
        else:
            opts.update(fully_open="完全拉开", fully_closed="完全合上", halt="停止移动")
        for literal, unit in _UNIT.findall(text):
            value = int(literal)
            if unit in ("%", "％"):
                if device.kind == "lamp" and 1 <= value <= 100:
                    opts[f"brightness:{value}"] = f"亮度设为{value}%"
                if device.kind == "curtain" and value <= 100:
                    opts[f"position:{value}"] = f"开合位置设为{value}%"
            elif device.kind == "lamp" and 2700 <= value <= 6500:
                opts[f"kelvin:{value}"] = f"色温设为{value}K"
    opts.update(preserve="保持原样，不改它", stop="暂不处理")
    if len(opts) > 20:
        raise ValueError("too_many_options")
    return opts


def questions(room, text):
    if type(room) is not Room:
        raise ValueError("invalid_room")
    _text(text, 300)
    linked = _references(room, text)
    state = {"房间": room.name, "用户原话": text, "点名对象": {d.name: KINDS[d.kind] for d in linked}}

    def row(source, prompt, options):
        return dict(
            state=source,
            question=dict(kind="choice", question=prompt, options=list(options.values())),
            codes=list(options),
        )

    if not linked:
        return [row(state, _INTENT, _ROOM_ROUTES)]
    if len(linked) > 2:
        # Larger plans require a planner. Do not silently drop a third endpoint.
        return [row(state, _INTENT, {k: _ROUTES[k] for k in ("mentor", "stop")})]
    return [row(state, _INTENT, _ROUTES)] + [
        row({**state, "指定对象": d.name}, _ROLE, _choices(d, text)) for d in linked
    ]


def digest(room, text):
    raw = [VERSION, room.name, [(d.name, d.kind, d.channels) for d in room.devices], questions(room, text)]
    return hashlib.sha256(json.dumps(raw, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Decision:
    route: str
    steps: tuple[tuple[str, str], ...] = ()
    preserve: tuple[str, ...] = ()


def resolve(room, text, choices):
    """Return requested final goals. No implicit turn-on, retries, or partial results."""
    rows = questions(room, text)
    if (
        type(choices) not in (tuple, list)
        or len(choices) != len(rows)
        or any(v is not None and v not in r["codes"] for v, r in zip(choices, rows, strict=True))
    ):
        raise ValueError("invalid_model_choices")
    route, *votes = choices
    stop = Decision("stop")
    if route in ("stop", None):
        return stop
    if route == "mentor":
        return Decision("mentor")
    if route == "inventory":
        return Decision("inventory")
    if route in ("all_on", "all_off"):
        steps = tuple((d.name, route[4:]) for d in room.devices if d.kind == "lamp")
        return Decision("write", steps) if steps else stop
    if any(v in (None, "stop") for v in votes):
        return stop
    items = [(r["state"]["指定对象"], v) for r, v in zip(rows[1:], votes, strict=True)]
    actions = tuple((n, v) for n, v in items if v != "preserve")
    keep = tuple(n for n, v in items if v == "preserve")
    if not actions:
        return stop
    reads = [v in ("status", "lux", "motion") for n, v in actions]
    if route == "read":
        return Decision("read", actions, keep) if all(reads) else stop
    if any(reads) or len(actions) != {"one": 1, "pair": 2}[route]:
        return stop
    if any(v == "run" for n, v in actions) and len(items) != 1:
        return stop
    return Decision("write", actions, keep)


def training_rows(room, text, labels):
    rows = questions(room, text)
    review = resolve(room, text, labels)
    if (
        None in labels
        or (labels[0] in ("stop", "mentor") and any(k != "stop" for k in labels[1:]))
        or (labels[0] != "stop" and review.route == "stop")
    ):
        raise ValueError("inconsistent_supervision")
    return [
        dict(
            state=json.dumps(row["state"], ensure_ascii=False),
            questions=[row["question"] | {"gold": row["codes"].index(k)}],
        )
        for row, k in zip(rows, labels, strict=True)
    ]


def infer(room, text, score_rows):
    """One batch of independent questions. Abstain on ties, reject malformed data."""
    rows = questions(room, text)
    key = digest(room, text)
    scores, elapsed = score_rows([(r["state"], r["question"]) for r in rows])
    if type(elapsed) is not int or elapsed < 0 or len(scores) != len(rows):
        raise ValueError("invalid_scoring_batch")
    votes = []
    for row, values in zip(rows, scores, strict=True):
        if (
            type(values) not in (tuple, list)
            or len(values) != len(row["codes"])
            or not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in values)
            or not math.isclose(sum(values), 1, abs_tol=1e-4)
        ):
            raise ValueError("invalid_option_probabilities")
        peak = max(values)
        votes.append(row["codes"][values.index(peak)] if values.count(peak) == 1 else None)
    if key != digest(room, text) or rows != questions(room, text):
        raise ValueError("input_changed")
    return resolve(room, text, votes), elapsed
