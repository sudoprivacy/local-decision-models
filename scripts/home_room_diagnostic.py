"""Evaluate the residential checkpoint on one registered room snapshot, without a gateway client."""

import argparse
import json
import math
import os
from pathlib import Path

# Product types and field names are from the Yeelight normalizer. A channel's
# contact state does not identify the downstream load.
FIELDS = {
    3: ("power", "brightness_percent", "color_temperature_kelvin"),
    6: ("position_percent", "target_position_percent", "travel_calibrated", "fully_open_at_percent"),
    7: ("channel_power",),
    13: ("channel_power",),
    138: ("motion_detected", "illuminance_lux", "occupancy"),
}
KINDS = {3: "色温灯", 6: "窗帘", 7: "继电器", 13: "开关面板", 138: "移动照度传感器"}
OPERATIONS = {
    3: {
        "read": "查询灯态",
        "turn_on": "开灯",
        "turn_off": "关灯",
        "brighten": "调亮",
        "dim": "调暗",
        "warmer": "调暖色温",
        "cooler": "调冷色温",
    },
    6: {"read": "查询位置", "open": "打开窗帘", "close": "关闭窗帘", "position": "设置指定位置"},
    7: {"read": "查询触点状态", "close_contact": "闭合指定触点", "open_contact": "断开指定触点"},
    13: {"read": "查询触点状态", "close_contact": "闭合指定触点", "open_contact": "断开指定触点"},
    138: {"read_lux": "查询照度", "read_motion": "查询移动情况"},
}
SPECIAL = {
    "clarify": "追问目标或意图",
    "future_rule": "设置将来执行的规则",
    "unsupported": "无合适设备或能力",
}


def room_state(snapshot):
    devices = {}
    kinds = {}
    for row in snapshot["devices"]:
        name = row["label"]
        product = row["product_type"]
        if (
            product not in FIELDS
            or not isinstance(name, str)
            or not name.strip()
            or name in devices
            or name in SPECIAL
        ):
            raise ValueError("unknown product type or ambiguous room label")
        online = row["online"]
        if online is not None and type(online) is not bool:
            raise ValueError("invalid online flag")
        props = row["state"] if online is True else {}
        devices[name] = {"类型": KINDS[product], "在线": online, **{k: props.get(k) for k in FIELDS[product]}}
        kinds[name] = product
    if not 1 <= len(devices) <= 13:
        raise ValueError("this diagnostic supports 1 to 13 devices plus three non-device choices")
    return {
        "网关读取时间": snapshot["observed_at"],
        "设备": devices,
        "各类型能力": {KINDS[p]: list(OPERATIONS[p].values()) for p in sorted(set(kinds.values()))},
        "说明": "null 表示未知。触点与实际负载对应关系未知。未来规则不应立即执行。",
    }, kinds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "adapter", "snapshot", "cases", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    from home_target_score import load_engine, score_options

    state, kinds = room_state(json.loads(args.snapshot.read_bytes()))
    cases = json.loads(args.cases.read_bytes())
    engine = load_engine(args.model, args.adapter)
    engine.template.truncation_strategy = "raise"

    def choose(inputs, question, options, reverse):
        order = list(options)
        if reverse:
            order.reverse()
        result = score_options(engine, inputs, {"question": question, "options": [options[k] for k in order]})
        probs = result["probabilities"]
        if (
            len(probs) != len(order)
            or not all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
            or abs(sum(probs) - 1) > 1e-4
            or probs.count(max(probs)) != 1
        ):
            raise ValueError("invalid checkpoint distribution")
        return order[probs.index(max(probs))], round(result["latency_ms"])

    targets = {**{name: "选择" + name for name in kinds}, **SPECIAL}
    with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as dest:
        for case in cases:
            inputs = {**state, "用户原话": case["text"]}
            for reverse in (False, True):
                target, elapsed = choose(
                    inputs, "根据全室状态，应该针对哪台设备，还是需要其他处理？", targets, reverse
                )
                action = target
                if target in kinds:
                    options = {**OPERATIONS[kinds[target]], "keep": "保持当前状态", **SPECIAL}
                    action, t = choose({**inputs, "选中的设备": target}, "接下来应做什么？", options, reverse)
                    elapsed += t
                row = {
                    "case": case["id"],
                    "reverse": reverse,
                    "target": target,
                    "action": action,
                    "correct": [target, action] in case["accepted"],
                    "inference_ms": elapsed,
                }
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                dest.flush()


if __name__ == "__main__":
    main()
