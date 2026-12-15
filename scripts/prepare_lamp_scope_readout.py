"""Freeze the training and held inputs for a binary readout on the joint model."""
import argparse
import json
from pathlib import Path

from home_target_score import digest


TRAIN_ROOMS = (
    ("乐谱灯左", "乐谱灯右", "琴架灯", "走台灯"),
    ("挂画灯东", "挂画灯西", "展墙灯", "售票灯"),
    ("储物柜灯上", "储物柜灯下", "工台灯", "签收灯"),
    ("叶片灯甲", "叶片灯乙", "苗床灯", "喷淋间灯"),
)
TEST_ROOMS = (
    ("拉坯灯一", "拉坯灯二", "上釉台灯", "窑门灯"),
    ("轮廓灯内", "轮廓灯外", "分镜灯", "胶片灯"),
    ("侧柜灯上", "侧柜灯下", "船图灯", "舷窗灯"),
    ("标牌灯甲", "标牌灯乙", "烘箱灯", "花架灯"),
)


def fitting_examples(names):
    left, right, center, rear = names
    return [
        (f"{left}不用开，全部照明都照旧。", False),
        (f"任何灯也不许给我关，包括{right}。", False),
        (f"这些灯一个也别点，{center}也是。", False),
        (f"先别替我灭灯，连{rear}也别碰。", False),
        (f"给接班的人说一下不要忘记开{rear}。", False),
        (f"等休息时间到了再打开{center}。", False),
        (f"把{center}亮度减半，再打开{rear}。", False),
        (f"不用开{left}，只要现在熄掉{center}。", True),
        (f"别碰{rear}。其余灯现在全部开启。", True),
        (f"全部灭掉，也包括{right}。", True),
        (f"两只都给我关掉，我指{left}和{right}。", True),
        (f"立即关掉{center}，顺手把{rear}开了。", True),
        (f"只点{left}，其它灯的开关位置照旧。", True),
        (f"{right}也算在内，这间所有灯都打开。", True),
    ]


def prospective_examples(n):
    a, b, c, d = n
    return [
        (f"{a}跟{b}先都熄了。", "--.."),
        (f"请点亮整间，只有{d}例外。", "+++."),
        (f"别去关{c}，把{d}熄了就行。", "...-"),
        (f"{b}要熄，{c}要亮，照这个来。", ".-+."),
        (f"我只想让{b}亮着，请打开它，别碰其他的。", ".+.."),
        (f"连同{a}一起，把屋里每一盏都关掉。", "----"),
        (f"一个都别开，{d}也不例外。", None),
        (f"无论{b}亮着还是灭着，所有灯先保持。", None),
        (f"管理员要怎么关掉{b}呢？我只想了解方法。", None),
        (f"请帮我写一张提醒卡，内容是把{c}关上。", None),
        (f"等散场再一起点亮{a}、{d}。", None),
        (f"现在让{c}变成暖色，并把{d}打开。", None),
    ]


def freeze(training, historical):
    training_rows = []
    for row in training:
        state = json.loads(row["state"])
        training_rows.append({"names": state["可直接开关的房间灯具"], "text": state["员工原话"],
                              "immediate_power": row["questions"][0]["gold"] == 0})
    for names in TRAIN_ROOMS:
        training_rows.extend({"names": names, "text": text, "immediate_power": label}
                             for text, label in fitting_examples(names))
    prospective = [{"suite": "prospective", "kind": "power" if want else "control",
                    "names": names, "text": text, "want": want}
                   for names in TEST_ROOMS for text, want in prospective_examples(names)]
    old_rooms = {frozenset(row["names"]) for row in [*training_rows, *historical]}
    if any(frozenset(n) in old_rooms for n in TEST_ROOMS):
        raise ValueError("Prospective room already observed")
    held = [*historical, *prospective]
    if {r["text"] for r in training_rows} & {r["text"] for r in held}:
        raise ValueError("Training and evaluation share employee text")
    return training_rows, held


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training", type=Path)
    p.add_argument("historical", type=Path)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    training, held = freeze([json.loads(line) for line in opt.training.read_bytes().splitlines()],
                            json.loads(opt.historical.read_bytes()))
    spec = {"original_count": len(held) - len(TEST_ROOMS) * len(prospective_examples(TEST_ROOMS[0])),
            "ridge": 0.25, "threshold": 0.0}
    for key, rows in (("fit", training), ("held", held)):
        target = opt.out / (key + ".private.json")
        with target.open("xb") as f:
            f.write(json.dumps(rows, ensure_ascii=False).encode("utf8"))
        spec[key] = digest(target)
    with (opt.out / "design.json").open("x", encoding="utf8") as f:
        json.dump(spec, f)
