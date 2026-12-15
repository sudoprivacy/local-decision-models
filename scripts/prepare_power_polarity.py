"""Freeze synthetic per-lamp and request-wide polarity supervision before office replay."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SYMBOLS = ".+-"
INTENTS = ("hold", "on", "off", "mixed")


def direction(goals):
    if goals is None:
        return "hold"
    if not goals or set(goals) - set(SYMBOLS):
        raise ValueError("Invalid lamp power goals")
    changes = set(goals) - {"."}
    if changes == {"+"}:
        return "on"
    if changes == {"-"}:
        return "off"
    return "mixed" if changes else "hold"


def contrast_set(names, held):
    a, b, c, d = names
    if held:
        return [
            (f"照明一个都先别开，{a}也算。", None),
            (f"{b}和其余照明都不要熄。", None),
            (f"{a}不管，其它现有灯一起点起来。", ".+++"),
            (f"{a}不管，其它现有灯一起灭掉。", ".---"),
            (f"把{a}和{b}一块儿点着，其余按原样。", "++.."),
            (f"把{a}和{b}一块儿熄掉，其余按原样。", "--.."),
            (f"点亮{c}，{d}该灭；另外两处不要动。", "..+-"),
            (f"熄掉{c}，{d}该亮；另外两处不要动。", "..-+"),
            (f"把这里每盏照明打开，包括{d}。", "++++"),
            (f"把这里每盏照明关掉，包括{d}。", "----"),
            (f"先别碰{b}，只熄{c}。", "..-."),
            (f"先别碰{b}，只点{c}。", "..+."),
            (f"有人让你熄{a}和{b}吗？我只想问问。", None),
            (f"怎么把{c}以外的照明都熄掉？", None),
            (f"散场后点起{d}，现在按原样。", None),
            (f"{a}调到暖色，同时把{d}点亮。", None),
        ]
    return [
        (f"不许把任何盏点亮，连{d}也不许。", None),
        (f"先不做灭灯操作，包括{a}。", None),
        (f"把{b}留原样，全屋其他灯现在点亮。", "+.++"),
        (f"把{b}留原样，全屋其他灯现在熄掉。", "-.--"),
        (f"{a}和{b}都开起来，保持其余设备。", "++.."),
        (f"{a}和{b}都关掉，保持其余设备。", "--.."),
        (f"让{a}点亮，{b}熄掉。", "+-.."),
        (f"让{a}熄掉，{b}点亮。", "-+.."),
        (f"这屋全部照明即刻打开，{c}也开。", "++++"),
        (f"这屋全部照明即刻关闭，{c}也关。", "----"),
        (f"不要打开{a}，请点亮{d}就好。", "...+"),
        (f"不要熄掉{a}，请关闭{d}就好。", "...-"),
        (f"现在是否应该关{a}、{b}？", None),
        (f"告诉我全屋除了{d}怎么开。", None),
        (f"明天下班前关闭{a}和{c}。", None),
        (f"现在把{a}调暗，同时点亮{c}。", None),
    ]


def synthetic_rows(rooms, held):
    return [
        dict(text=text, names=list(names), want=goal, suite="polarity_transfer")
        for names in rooms
        for text, goal in contrast_set(names, held)
    ]


def prepare(training_files, prior_tests, output):
    train_rooms = [
        ("茶廊灯上", "茶廊灯下", "书阁灯", "取水灯"),
        ("版画灯东", "版画灯西", "宣纸灯", "墨砚灯"),
        ("模架灯甲", "模架灯乙", "工单灯", "仓位灯"),
        ("曲谱灯左", "曲谱灯右", "场边灯", "场刊灯"),
    ]
    test_rooms = [
        ("庭壁灯一", "庭壁灯二", "桌牌灯", "酒架灯"),
        ("侧廊灯南", "侧廊灯北", "雨棚灯", "镜柜灯"),
        ("书桌灯甲", "书桌灯乙", "陈设灯", "茶柜灯"),
    ]
    held = list(prior_tests) + synthetic_rows(test_rooms, True)
    held_text = {row["text"] for row in held}
    groups = defaultdict(dict)
    excluded = 0
    for source in training_files:
        for line in source.read_text("utf8").splitlines():
            row = json.loads(line)
            state = json.loads(row["state"])
            names, text = state["可直接开关的房间灯具"], state["员工原话"]
            if text in held_text:
                excluded += 1
                continue
            qs = row["questions"]
            goal = None if qs[0]["gold"] else "".join(SYMBOLS[q["gold"]] for q in qs[1:])
            if goal is not None and len(goal) != len(names):
                raise ValueError("Missing member label")
            kind = direction(goal)
            groups[kind][(text, tuple(names))] = dict(text=text, names=names, want=goal)
    rng = random.Random(150)
    training = []
    for kind in INTENTS:
        rows = list(groups[kind].values())
        rng.shuffle(rows)
        training.extend(rows[:80])
    training.extend(synthetic_rows(train_rooms, False))
    if {r["text"] for r in training} & held_text:
        raise ValueError("Held wording occurs in training")
    if {tuple(r["names"]) for r in training} & set(test_rooms):
        raise ValueError("Transfer room used for training")
    rng.shuffle(training)
    spec = {"ridge": 2.0, "excluded_held_text_rows": excluded}
    for group, rows in (("fit", training), ("held", held)):
        p = output / (group + ".private.json")
        with p.open("x", encoding="utf8") as f:
            json.dump(rows, f, ensure_ascii=False)
        spec[group] = hashlib.sha256(p.read_bytes()).hexdigest()
    (output / "design.json").write_text(json.dumps(spec), "utf8")
    return {k: sum(direction(r["want"]) == k for r in training) for k in INTENTS}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training", type=Path, nargs="+", required=True, help="Synthetic joint-model training JSONL files"
    )
    parser.add_argument(
        "--prior-tests",
        type=Path,
        nargs="+",
        required=True,
        help="Frozen held-out JSON arrays in evaluation order",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prior = [row for path in args.prior_tests for row in json.loads(path.read_bytes())]
    print(json.dumps(prepare(args.training, prior, args.output)))
