"""Create counterfactual channel and state pairs for the synthetic contact trial."""

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

from home_contact_menu import contact_menu


def samples(held=False):
    rng = random.Random(181 if held else 537)
    names = ("天井柜", "蓝屿盒", "绢屏", "紫藤盒", "云窗", "画廊柜") if held else (
        "联展柜", "吊顶盒", "珊瑚开关", "茶室模块", "书房盒", "长桌侧柜", "石青柜", "岩灰开关",
        "西楼面板", "库门模块", "雨棚控制器", "南门按钮",
    )
    for layout in range(2 if held else 16):
        count = 6 if held or layout % 3 else 2
        devices = []
        for index, name in enumerate(rng.sample(names, count)):
            panel = index % 2 == 0
            label = ("开关面板" if panel else "双路继电器") + str(index + 1 + 2 * layout)
            ports = 1 if count == 6 and index in (0, 2) else 2
            devices.append(dict(label=label, display_name=name, product_type=13 if panel else 7,
                                online=True, state={"channel_power": {str(i + 1): rng.choice([False, True])
                                                                     for i in range(ports)}}))
        # Every pair uses the same inventory in the same order. Only the addressed port changes.
        for block in range(4):
            rows = copy.deepcopy(devices)
            rng.shuffle(rows)
            device = rng.choice([r for r in rows if len(r["state"]["channel_power"]) == 2])
            label = device["label"]
            name = device["display_name"] if held or block != 2 else label
            goal = bool(block % 2)
            verb = rng.choice(("闭合", "接通", "合上")) if goal else rng.choice(("断开", "切断", "分闸"))
            ports = device["state"]["channel_power"]
            for form in range(2):
                for c, numeral in enumerate(("一", "二"), 1):
                    ports.update({"1": not goal, "2": not goal})
                    if held:
                        raw = (f"我指的是{name}，请{verb}它的第{numeral}个输出。", f"在{name}上操作：{verb}第{c}路。")[form]
                    else:
                        raw = ((f"请把{name}的第{numeral}路{verb}，其余设备保持原样。",
                                f"只需{verb}{name}的输出{c}，别动别的。"),
                               (f"{name}第{c}路，麻烦{verb}一下。",
                                f"请{verb}{name}第{numeral}路触点。"))[layout % 2][form]
                    yield raw, copy.deepcopy(rows), (label, c, goal)
                    if form == 0:
                        ports[str(c)] = goal
                        yield raw, copy.deepcopy(rows), "unchanged"
            if held:
                negative = (f"我在问怎样{verb}{name}一号输出，先不要动。", f"先{verb}{name}第一路，再关灯。")
            else:
                negatives = (
                    (f"别{verb}{name}的一号路。", f"先{verb}{name}一路，再把窗帘拉上。"),
                    (f"如果明天开会就{verb}{name}一路。", f"把{name}第一和第二路都{verb}。"),
                    (f"看看{name}第一路开着吗。", f"从{name}的一二两路中选一个来{verb}吧。"),
                    (f"教我怎么{verb}{name}第一路。", f"{name}第六路{verb}一下。"),
                )
                negative = negatives[(layout + block) % len(negatives)]
            yield negative[0], copy.deepcopy(rows), "other"
            yield negative[1], copy.deepcopy(rows), "clarify"


def prepare(path):
    rng = random.Random(7003)
    rows = []
    held = list(samples(held=True))
    held_text = {raw for raw, _, _ in held}
    for raw, devices, answer in samples():
        if raw in held_text:
            raise ValueError("Training overlaps held text")
        state, question, options = contact_menu(raw, devices)
        keys = list(options)
        rng.shuffle(keys)
        rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
            {"kind": "choice", "question": question, "options": [options[k] for k in keys], "gold": keys.index(answer)}]})
    rng.shuffle(rows)
    data = path / "data"
    data.mkdir()
    train = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    (data / "train.jsonl").write_bytes(train)
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).touch()
    frozen = json.dumps(held, ensure_ascii=False).encode()
    (path / "held.private.json").write_bytes(frozen)
    design = dict(rows=len(rows), steps=len(rows) // 4, train=hashlib.sha256(train).hexdigest(),
                  held=hashlib.sha256(frozen).hexdigest(), no_overlap=True)
    (path / "design.json").write_text(json.dumps(design), encoding="utf-8")
    return design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(prepare(parser.parse_args().output))
