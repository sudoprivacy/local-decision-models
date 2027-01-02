"""Derive offline capability checks from the registered room, never from model output.

Only use with the sealed, advice-only planner. Do not send this list to an
execution endpoint. Keep the generated catalog, labels and reports private.
"""

from __future__ import annotations

from collections import Counter

import home_base_room_matrix as matrix
from home_base_prepare import encoded, sha

from ldm import home_base as home

_TARGETS = {
    "lamp": (
        ("on", "请打开{name}"),
        ("off", "请关闭{name}"),
        ("brightness", "把{name}的亮度调到{value}%", 60),
        ("kelvin", "将{name}的色温调到{value}K", 4000),
    ),
    "curtain": (
        ("fully_open", "把{name}完全拉开"),
        ("fully_closed", "把{name}完全合上"),
        ("halt", "让{name}停止移动"),
        ("position", "请把{name}的位置调到{value}%", 35),
    ),
    "sensor": (("lux", "查询{name}的照度"), ("motion", "查询{name}有没有检测到移动")),
    "scene": (("run", "请执行已登记的场景「{name}」"),),
}
_BACKLIGHT = (("backlight_on", "打开{name}的背光"), ("backlight_off", "关闭{name}的背光"))
_CHANNEL = (("close", "闭合{name}的第{value}路触点"), ("open", "断开{name}的第{value}路触点"))
_READ = {"lux", "motion", "status"}


def generate(doc):
    """One deterministic case per registered endpoint/operation/channel, plus three room cases."""
    registry = matrix.service._registered_names(doc)
    room = matrix.from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )
    cases = {}

    def add(text, family, route, steps):
        label = dict(text=text, family=family, route=route, steps=steps, preserve=[])
        if text in cases:
            raise ValueError("ambiguous_probe_text")
        matrix._target(label, room)
        cases[text] = label

    lamps = []
    for device in sorted(room.devices, key=lambda d: d.name):
        name = device.name
        if device.kind == "lamp":
            lamps.append(name)
        ops = [] if device.kind == "scene" else [("status", "查询{name}的状态")]
        if device.kind in ("panel", "relay"):
            ops.extend(_BACKLIGHT)
            for channel in device.channels:
                ops.extend((action, phrase, channel) for action, phrase in _CHANNEL)
        else:
            ops.extend(_TARGETS[device.kind])
        for action, phrase, *values in ops:
            text = phrase.format(name=name, value=values[0] if values else None)
            _, alias = matrix.service._view(doc, text, registry)
            if alias or home._references(room, text) != (device,):
                raise ValueError("ambiguous_probe_device")
            route = "read" if action in _READ else "write"
            add(text, f"{device.kind}_{action}", route, [[name, action, *values]])
    add("列出本房间的全部设备", "inventory", "inventory", [])
    if lamps:
        for action, text in [("on", "打开本房间的所有灯"), ("off", "关闭本房间的所有灯")]:
            add(text, "all_" + action, "write", [[name, action] for name in lamps])
    return list(cases.values())


def audit(doc, labels, rows, *, kit):
    """Verify complete request/response bindings, returning only aggregate counts."""
    expected = generate(doc)
    if encoded(expected) != encoded(labels):
        raise ValueError("different_capability_suite")
    room = matrix.from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )
    key = matrix.service.session_key(kit, sha(encoded(doc)), **matrix._FLAGS)
    seen = set()
    groups = {}
    total = Counter()
    for label, (request, reply) in zip(labels, rows, strict=True):
        if (
            request["kit"] != key
            or request["text"] != label["text"]
            or request["id"] in seen
            or matrix.service.unpack(request, reply) != reply
        ):
            raise ValueError("different_capability_response")
        seen.add(request["id"])
        wanted, actual = matrix._target(label, room), matrix._intent(reply["plan"])
        outcome = matrix._classify(wanted, actual)
        item = Counter(
            total=1,
            exact=int(outcome == "exact"),
            bad_write=int(actual.route == "write" and actual != wanted),
        )
        if outcome != "exact":
            item[outcome] += 1
        groups.setdefault(label["family"], Counter()).update(item)
        total.update(item)
    return dict(total=dict(total), families={k: dict(v) for k, v in sorted(groups.items())})
