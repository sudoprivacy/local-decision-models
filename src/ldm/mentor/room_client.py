"""MossWork display adapter for the local, synthetic whole-room session.

Optional handoffs stay with the local teacher. No live readings or dispatch.
Both the planner and the zipapp use the exact same immutable catalog bytes.
"""

from __future__ import annotations

import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

from . import nine_wire


def fixture():
    """One demo catalog. No import or projection of a private site inventory."""
    devices = [
        dict(label=label, display_name=name, product_type=3, state={})
        for name, label in nine_wire.LAMPS.items()
    ]
    devices.append(dict(label="窗帘1", product_type=6, state={}))
    for prefix, product, counts in (
        ("开关面板", 13, (1, 1, 2, 2)),
        ("双路继电器", 7, (2, 2)),
        ("移动照度传感器", 138, (0, 0)),
    ):
        for i, count in enumerate(counts, 1):
            state = {"channel_power": {str(n + 1): None for n in range(count)}} if count else {}
            devices.append(dict(label=f"{prefix}{i}", product_type=product, state=state))
    return dict(
        room="办公室",
        registered_rooms=["办公室", "茶室"],
        registered_scenes=["下班离场"],
        snapshot=dict(devices=devices),
    )


def catalog_bytes():
    from home_base_prepare import encoded

    return encoded(fixture())


def _endpoints():
    from ldm.home_base import Device

    doc = fixture()
    kinds = {3: "lamp", 6: "curtain", 7: "relay", 13: "panel", 138: "sensor"}
    devices = {}
    for row in doc["snapshot"]["devices"]:
        name = row.get("display_name") or row["label"]
        channels = tuple(map(int, row["state"].get("channel_power", {})))
        devices[name] = Device(name, kinds[row["product_type"]], channels)
    for scene in doc["registered_scenes"]:
        devices[scene] = Device(scene, "scene")
    return devices


def _step(step, devices):
    name = step["device"]
    device = devices[name]
    op = step["operation"]
    if op == "status":
        return f"查询{name}的状态"
    if device.kind == "lamp":
        if op in ("on", "off"):
            return ("打开" if op == "on" else "关闭") + name
        if op == "brightness":
            return f"把{name}亮度调到 {step['value']}%"
        if op == "kelvin":
            return f"把{name}色温调到 {step['value']} K"
    elif device.kind == "curtain":
        if op == "position":
            return f"把{name}的位置调到 {step['value']}%"
        return {
            "fully_open": f"完全拉开{name}",
            "fully_closed": f"完全合上{name}",
            "halt": f"让{name}停止移动",
        }[op]
    elif device.kind in ("panel", "relay"):
        if op in ("open", "close") and step["channel"] in device.channels:
            action = "断开" if op == "open" else "闭合"
            return f"{action}{name}的第 {step['channel']} 路触点"
        return {"backlight_on": "打开", "backlight_off": "关闭"}[op] + name + "自身背光"
    elif device.kind == "sensor":
        return f"查询{name}的" + {"lux": "照度", "motion": "移动检测结果"}[op]
    elif device.kind == "scene" and op == "run":
        return f"运行「{name}」场景"
    raise ValueError("unsupported_preview_step")


def _body(plan, *, catalog_room=None):
    devices = _endpoints() if catalog_room is None else {d.name: d for d in catalog_room.devices}
    route = plan["route"]
    if route == "stop":
        if plan.get("abstained") == "single_delay_unconfirmed":
            return "暂未确认是否只需延时执行一次。请说明要执行一次还是重复执行。"
        # A stop can also be a withdrawal. Explain the scope without inventing a reason.
        room = fixture()["room"] if catalog_room is None else catalog_room.name
        return (
            f"本次未生成操作计划。当前只预览「{room}」里的设备。如需操作，请说明要改哪些设备、哪些保持原样。"
        )
    if route == "mentor":
        return "建议交给规划助手进一步处理。本次只显示建议，未转交。"
    if route == "inventory":
        listed = "、".join(n for n, d in devices.items() if d.kind != "scene")
        scenes = "、".join(n for n, d in devices.items() if d.kind == "scene")
        count = sum(d.kind != "scene" for d in devices.values())
        summary = f"模拟房间有 {count} 台设备，包括{listed}。"
        return summary + (f"\n可用场景有「{scenes}」。" if scenes else "")
    parts = [_step(s, devices) for s in plan["steps"]]
    if route == "read":
        if plan["preserve"]:
            raise ValueError("unexpected_read_preservation")
        return "计划" + "，".join(parts) + "。本次没有读取现场数据。"
    for name in plan["preserve"]:
        if name not in devices or devices[name].kind == "scene":
            raise ValueError("unsupported_preserve_target")
        parts.append(f"{name}保持不变")
    body = "计划" + "，".join(parts) + "。"
    if catalog_room is not None:
        # A capability-only catalog supplies no power state, even when an
        # endpoint happens to have the same name as a demo lamp.
        return body
    dark = {d["display_name"] for d in nine_wire.synthetic_room("")["devices"] if not d["state"]["power"]}
    for step in plan["steps"]:
        if step["operation"] in ("brightness", "kelvin") and step["device"] in dark:
            body += f"\n模拟房间里的{step['device']}初始为关闭状态，无法直接调整。这组操作不能按原计划执行。"
    return body


def planner(directory, kit, *, delay_review=False, timeline=False):
    import home_base_room_service as service

    pin = service.sha(catalog_bytes())
    key = service.session_key(kit, pin, registered_names=True, lamp_sets=True, room_options=True)
    path = directory / (key[:24] + ".sock")

    def preview(text):
        request = service.packet(kit, pin, text, registered_names=True, lamp_sets=True, room_options=True)
        answer = service.unpack(request, service.wire.exchange(path, request))
        body = _body(answer["plan"])
        who = "本地 9B 基模" if answer["batches"] else "本地目录核对"
        timing = f"{who} · 规划用时 {answer['planner_ms']} 毫秒"
        if delay_review and answer["plan"]["route"] == "mentor":
            from . import room_delay

            start = time.monotonic_ns()
            proposal = room_delay.resolve(text, timeline=True) if timeline else room_delay.resolve(text)
            elapsed = (time.monotonic_ns() - start) // 1_000_000
            timing += f" · 本地补充核对 {elapsed} 毫秒"
            body = room_delay.render(proposal) if proposal else "未能核实完整方案，请补充或拆分要求。"
        return f"**合成房间 · 仅预览**\n\n{body}\n\n{timing} · 未操作设备，未创建预约。"

    return preview


def main(kit, *, delay_review=False, timeline=False):
    from .office_preview import serve

    parser = ArgumentParser(allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--catalog", action="store_true")
    group.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.catalog:
        sys.stdout.buffer.write(catalog_bytes())
        return
    directory = args.directory or Path("/run/user") / str(os.getuid()) / "ldm-preview"
    if not directory.is_absolute():
        raise SystemExit("Expected absolute worker directory")
    serve(
        sys.stdin.buffer,
        sys.stdout.buffer,
        room_preview=planner(directory, kit, delay_review=delay_review, timeline=timeline),
    )
