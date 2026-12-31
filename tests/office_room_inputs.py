"""Synthetic user turns for office_room_native.py. This module supplies no model answers."""

import hashlib
import json
from pathlib import Path


def turns():
    lamp, panel, relay, curtain, sensor = "阅读灯", "开关面板1", "双路继电器1", "窗帘1", "移动照度传感器1"
    for casual in (False, True):
        for device, field, values in [
            (lamp, "亮度", ("50%", "40%")),
            (lamp, "色温", ("4200K", "4000K")),
            (curtain, "位置", ("25%", "0%")),
        ]:
            for value in values:
                if casual:
                    yield f"{device}{field}麻烦改为{value}吧"
                else:
                    yield f"把{device}的{field}调到{value}"
        for name in panel, relay:
            for verb in ("打开", "关闭"):
                yield f"{name}自身的背光帮我{verb}" if casual else f"{verb}{name}的背光"
            for verb in ("闭合", "断开"):
                yield f"{name}的第2路请帮我{verb}" if casual else f"{verb}{name}第2路触点"
    yield from (
        f"查一下{sensor}的照度",
        f"{sensor}有没有检测到移动",
        "办公室都有哪些设备？",
        "过20秒打开开关面板1的背光",
        "断开开关面板1第6路触点",
        "闭合茶室的双路继电器1的第2路",
        "把阅读灯亮度调成160%",
        "只解释“闭合开关面板1第2路触点”是什么意思，不要执行",
        "打开开关面板1的背光。算了，取消",
        "打开移动照度传感器1的照明功能",
        "闭合开关面板1第2路触点并打开双路继电器1的背光",
        "把阅读灯亮度调到50%，窗帘1保持原样",
    )


def records():
    def device(label, product_type, **extra):
        state = {"channel_power": {"1": None, "2": None}} if product_type in (7, 13) else {}
        return dict(label=label, product_type=product_type, state=state, **extra)

    for text in turns():
        nodes = [
            device("灯1", 3, display_name="阅读灯"),
            device("开关面板1", 13),
            device("双路继电器1", 7),
            device("窗帘1", 6),
            device("移动照度传感器1", 138),
        ]
        yield dict(
            room="办公室",
            registered_rooms=["办公室", "茶室"],
            registered_scenes=[],
            snapshot=dict(devices=nodes),
            text=text,
        )


def batch():
    return b"".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")).encode() + b"\n" for r in records()
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    if output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Choose a private output outside the checkout.")
    data = batch()
    with output.open("xb") as stream:
        stream.write(data)
    print(hashlib.sha256(data).hexdigest())
