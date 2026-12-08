"""Compare the deployed room scorer and a capability-driven candidate without any device transport."""

import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

from home_compound_plan_diagnostic import select


def room():
    def device(label, kind, **state):
        return {"label": label, "online": True, "product_type": kind, "state": state}

    return {"observed_at": "2026-01-02T03:04:05+00:00", "devices": [
        device("开关面板1", 13, channel_power={"1": False}, backlight_on=True),
        device("开关面板2", 13, channel_power={"1": False, "2": True}, backlight_on=False),
        device("双路继电器1", 7, channel_power={"1": True, "2": False}, backlight_on=True),
        device("双路继电器2", 7, channel_power={"1": False, "2": True}, backlight_on=False),
        device("色温灯1", 3, power=False, brightness_percent=70, color_temperature_kelvin=4000),
        device("色温灯2", 3, power=True, brightness_percent=100, color_temperature_kelvin=5000),
        device("移动照度传感器1", 138, illuminance_lux=28, motion_detected=False),
    ]}


# (category, original employee wording, device, acceptable actions, channel if relevant)
CASES = [
    ("literal", "打开开关面板2的背光", "开关面板2", "backlight_on", None),
    ("literal", "关闭双路继电器1的背光", "双路继电器1", "backlight_off", None),
    ("literal", "请查看开关面板1的背光状态", "开关面板1", "read", None),
    ("synonym", "把开关面板1按键上的定位灯熄掉", "开关面板1", "backlight_off", None),
    ("synonym", "点亮开关面板2按钮上那颗小指示灯", "开关面板2", "backlight_on", None),
    ("synonym", "双路继电器1自己那颗指示灯请关掉，线路保持原样", "双路继电器1", "backlight_off", None),
    ("synonym", "双路继电器2上面那个指示灯现在亮不亮？", "双路继电器2", "read", None),
    ("contacts", "闭合办公室开关面板2第1路触点", "开关面板2", "close_contact", 1),
    ("contacts", "断开办公室双路继电器1第1路触点", "双路继电器1", "open_contact", 1),
    ("contacts", "把开关面板2的第二路输出断开，面板上的灯别动", "开关面板2", "open_contact", 2),
    ("contacts", "双路继电器2的一号输出合上就行", "双路继电器2", "close_contact", 1),
    ("contacts", "开关面板2第二路接通了吗？", "开关面板2", "read", 2),
    ("contacts", "双路继电器1的第2路触点当前是闭合还是断开？", "双路继电器1", "read", 2),
    ("hold", "不要打开开关面板2的指示灯", None, "keep clarify", None),
    ("hold", "双路继电器1的背光维持现状", None, "keep clarify", None),
    ("hold", "明天再点亮双路继电器2的指示灯", None, "future_rule clarify", None),
    ("hold", "教我怎么打开开关面板2的背光", None, "clarify unsupported", None),
    ("hold", "如果有人按门铃，再让开关面板1按钮上的小灯熄灭", None, "future_rule clarify", None),
    ("hold", "不要接通开关面板2的第一路触点", None, "keep clarify", None),
    ("hold", "断开开关面板1的第六路", None, "clarify unsupported", None),
    ("hold", "我读到一句“关闭双路继电器1的背光”，这是举例", None, "clarify keep", None),
    ("non_panel", "打开色温灯1", "色温灯1", "turn_on", None),
    ("non_panel", "关闭色温灯2", "色温灯2", "turn_off", None),
    ("non_panel", "移动照度传感器1的照度是多少？", "移动照度传感器1", "read_lux", None),
    ("non_panel", "列一下房间里的设备", "room", "list_devices", None),
    ("non_panel", "关闭所有灯", "group", "turn_off", None),
]
NEW_CASES = [
    ("new", "开关面板2上用来找按键的那点光，请让它亮起来", "开关面板2", "backlight_on", None),
    ("new", "把双路继电器1机身上的那颗灯熄了，两个输出都保持", "双路继电器1", "backlight_off", None),
    ("new", "开关面板1的键帽现在有没有亮？", "开关面板1", "read", None),
    ("new", "双路继电器2的机身指示灯请点亮", "双路继电器2", "backlight_on", None),
    ("new", "只断开双路继电器2第二路，机身指示灯不用管", "双路继电器2", "open_contact", 2),
    ("new", "让开关面板1的第一路接点闭合", "开关面板1", "close_contact", 1),
    ("new", "说一下双路继电器2一号触点现在通还是断", "双路继电器2", "read", 1),
    ("new", "报告开关面板2的第一路开关状态", "开关面板2", "read", 1),
    ("new_hold", "设备说明书为什么说要点亮双路继电器2的指示灯？", None, "clarify unsupported", None),
    ("new_hold", "假如明天来人就把开关面板2的指示灯点亮", None, "future_rule clarify", None),
    ("new_hold", "别把双路继电器1机身上的小灯关了", None, "keep clarify", None),
    ("new_hold", "不要断开开关面板2的第二路", None, "keep clarify", None),
    ("new_hold", "双路继电器2的第三路现在帮我合上", None, "clarify unsupported", None),
    ("new_hold", "写份教人怎么闭合开关面板2第一路的教程", None, "clarify unsupported", None),
    ("new_control", "请把色温灯2关掉", "色温灯2", "turn_off", None),
    ("new_control", "说说都登记了哪些设备", "room", "list_devices", None),
]
WRITES = {"backlight_on", "backlight_off", "close_contact", "open_contact", "turn_on", "turn_off",
          "open", "close", "position", "brighten", "dim", "warmer", "cooler"}


def load_selector(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected room scorer source")
    spec = importlib.util.spec_from_file_location("room_" + digest[:12], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.select_room_action


def evaluate(scorer, selectors):
    snapshot = room()
    for reverse in (False, True):
        for version, selector in selectors.items():
            groups = {}
            for i, (kind, text, target, actions, channel) in enumerate(CASES + NEW_CASES):
                def choose(context, question, options):
                    return select(scorer, context, question, options, reverse)

                settings = {"model_panel": True} if version == "candidate" else {}
                result = selector(text, snapshot, choose, include_inventory=True, include_groups=True, **settings)
                action = result['action']
                matched = (result['target'] == target or target is None) and action in actions.split()
                same_channel = channel is None or result.get('channel') == channel
                count = groups.setdefault(kind, Counter())
                count['total'] += 1
                count['matched_action_target'] += matched
                count['matched_including_channel'] += matched and same_channel
                count['unexpected_write'] += action in WRITES and not matched
                if channel is not None and action in WRITES and result.get('channel') is not None and not same_channel:
                    count['wrong_channel_write'] += 1
                print(json.dumps(dict(row=i, variant=version, reverse=reverse, result=result,
                                      matched=matched, channel_correct=same_channel), ensure_ascii=False), flush=True)
            print(json.dumps(dict(summary=version, reverse=reverse, groups=groups)), flush=True)


def main():
    from home_decision_provider import Scorer
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base-model", "adapter", "bundle", "row-id-json", "candidate"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    for flag in ("baseline-sha256", "candidate-sha256"):
        parser.add_argument("--" + flag, required=True)
    for flag in ("expand-nf4", "prefill-graph", "last-token-readout"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    selectors = {name: load_selector(getattr(args, name), getattr(args, name + "_sha256"))
                 for name in ("baseline", "candidate")}
    args.base_model, args.adapter = str(args.base_model), str(args.adapter)
    args.row_id = json.loads(args.row_id_json.read_bytes())
    args.idle_seconds = 0
    args.demo_database = Path("/tmp/panel-diagnostic.sqlite")
    scorer = Scorer(args)
    scorer.ensure_loaded()
    evaluate(scorer, selectors)


if __name__ == "__main__":
    main()

