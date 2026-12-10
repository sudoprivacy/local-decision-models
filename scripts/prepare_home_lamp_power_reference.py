"""Build matched synthetic power/scope contrasts for bounded ms-swift LoRA training."""

import hashlib
import json
import random
from pathlib import Path

from check_home_lamp_mixed_power import cases as mixed_cases
from check_home_lamp_set_training import cases as previous_cases
from home_lamp_power_reference import power_question, reference_question


PHRASES = {
    "single": ("就{v}{n}这一盏，其余维持不变。", "其余的照旧，只需让{n}{s}。", "其他灯别碰，这回只{v}{n}。",
               "今天仅管{n}，把它{s}就好。", "挑出{n}单独{v}，别的一概不动。"),
    "except": ("{n}维持原来的样子，剩余照明一律{v}。", "唯独保留{n}，把其他灯{s}。",
               "只漏下{n}这一盏，其余全{v}。", "{v}其余照明，记得跳过{n}。",
               "除了{n}以外，都要{s}；它自己照旧。"),
    "family": ("把{f}这组一起{s}，其他类别先不管。", "本轮只{v}成对的{f}。", "属于{f}的这几盏统统{v}就行。"),
    "all": ("所有照明一起{s}，一盏都别漏。", "全屋这几盏统一{v}，包含{n}。", "这里每一盏都要{s}。"),
    "other": ("{n}目前亮着没？", "先讲讲{n}怎么开，别操作。", "记录一下「把{n}关掉」。", "等下周才让{n}亮。",
              "把{n}的亮度调低一些。", "把窗帘升到一半。", "列出这间屋的灯具。", "第二块继电器的触点断开。"),
}
ROOMS = [
    ("壁龛灯", "阅读架灯", "前庭灯"), ("拱顶灯", "茶几灯", "花架灯"),
    ("长廊灯", "衣架灯", "琴架灯"), ("墙脚灯", "木架灯", "案台灯"),
    ("屏风灯", "储物灯", "侧廊灯"), ("屋檐灯", "外窗灯", "推车灯"),
    ("步梯灯", "圆台灯", "相框灯"), ("过厅灯", "门楣灯", "纸罩灯"),
]


def training_rows(root):
    randomizer = random.Random(231211)
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    for name in ("r20-evaluation.json", "fresh-evaluation.json", "review-evaluation.json"):
        held.update(raw for _, _, raw, *_ in previous_cases(root, name))
    mixed = json.loads((root / "frozen-design.private.json").read_bytes())
    held.update(text for _, text, *_ in mixed_cases(mixed))
    rows = []
    references = {"single": [], "except": [], "family": []}

    def row(frame, label, order):
        context, question, options = frame
        return {"state": json.dumps(context, ensure_ascii=False),
                "questions": [{"kind": "choice", "question": question,
                               "options": [options[key] for key in order], "gold": order.index(label)}]}

    for index in range(48):
        family, a, b = ROOMS[index % len(ROOMS)]
        names = [family + "1", family + "2", a, b]
        named = names[(index // len(ROOMS) + index) % len(names)]
        randomizer.shuffle(names)
        # Each contrast shares its actual power pattern and candidate order for every direction/scope.
        bits = randomizer.choice(range(1, 15))
        powers = {name: bool(bits & (1 << i)) for i, name in enumerate(names)}
        modes = ("single", "except") if index < 40 else ("all", "family")
        order = list(power_question("", powers)[2])
        if index % 2:
            randomizer.shuffle(order)
        for mode in modes:
            phrase = randomizer.choice(PHRASES[mode])
            for action, verb, state in (("turn_on", "打开", "点亮"), ("turn_off", "关闭", "熄灭")):
                raw = phrase.format(n=named, f=family, v=verb, s=state)
                if raw in held:
                    raise ValueError("Training/evaluation overlap")
                rows.append(row(power_question(raw, powers), (mode, action), order))
                if mode != "all":
                    frame = reference_question(raw, mode, names)
                    keys = list(frame[2])
                    randomizer.shuffle(keys)
                    references[mode].append(row(frame, "全部" + family if mode == "family" else named, keys))
        if index < 32:
            raw = PHRASES["other"][index % 8].format(n=named)
            if raw in held:
                raise ValueError("Training/evaluation overlap")
            rows.append(row(power_question(raw, powers), "other", order))
    for mode, count in (("single", 24), ("except", 24), ("family", 16)):
        rows.extend(randomizer.sample(references[mode], count))
    new = len(rows)
    old = []
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        record = json.loads(line)
        state = json.loads(record["state"])
        if (state.get("员工原话") or state.get("用户原话")) not in held:
            old.append(record)
    rows.extend(randomizer.sample(old, 320-new))
    randomizer.shuffle(rows)
    return rows, new, len(held)


def prepare(root):
    rows, new, held = training_rows(root)
    data = root / "data"
    data.mkdir(exist_ok=True)
    wire = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    (data / "train.jsonl").write_bytes(wire)
    for name in ("validation", "test"):
        (data / (name + ".jsonl")).write_bytes(b"")
    design = dict(steps=80, examples=len(rows), new_rows=new, rehearsal_rows=len(rows)-new,
                  held_texts=held, no_overlap=True, train=hashlib.sha256(wire).hexdigest())
    (root / "design.json").write_text(json.dumps(design), encoding="utf8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    prepare(parser.parse_args().root)
