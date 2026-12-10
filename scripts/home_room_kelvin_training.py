"""Prepare synthetic examples distinguishing a Kelvin endpoint, direction and delta."""

import hashlib
import json
import random
from pathlib import Path

from home_room_kelvin import kelvin_mode_question

FRAMES = {
    "set": ("{lamp}设为{k}K。", "麻烦把{lamp}的色温设定在{k}K。", "请将{lamp}调到{k}K。",
            "对{lamp}使用{k}K 这个色温值。", "现在把{lamp}改为{k}K。", "{lamp}最终定在{k}K。"),
    "lower": ("请把{lamp}往下降到{k}K。", "{lamp}降低到{k}K。", "把{lamp}色温下调至{k}K。",
              "{lamp}往低处调整，终点{k}K。", "把{lamp}调暖到{k}K。", "{lamp}降为{k}K吧。"),
    "raise": ("请把{lamp}往上调到{k}K。", "{lamp}升高到{k}K。", "把{lamp}色温上调至{k}K。",
              "{lamp}往高处调整，终点{k}K。", "把{lamp}调冷到{k}K。", "{lamp}升为{k}K吧。"),
    "delta": ("把{lamp}的色温降低{k}K。", "把{lamp}的色温升高{k}K。", "{lamp}色温加上{k}K。",
              "请给{lamp}的色温减去{k}K。", "{lamp}的读数再增加{k}K。", "让{lamp}比现在低{k}K。"),
    "other": ("{lamp}色温{k}K，替我把亮度升高。", "把{k}K的{lamp}熄灭。", "{lamp}现在{k}K，打开风扇。",
              "点亮那盏{k}K的{lamp}。", "{lamp}色温{k}K，我要调它的亮度。", "关掉{k}K的{lamp}电源。"),
    "passive": ("先别把{lamp}变成{k}K。", "请讲讲如何将{lamp}设为{k}K。", "{lamp}该不该调到{k}K？",
                "明天才把{lamp}设为{k}K。", "抄写“给{lamp}设置{k}K”。", "等我决定要不要给{lamp}用{k}K。"),
}
LAMPS = ("暖廊筒灯", "阅谱灯", "展柜灯", "走道灯", "餐边吊灯", "画架灯", "镜台灯", "床尾射灯")
VALUES = (2780, 3150, 3640, 3910, 4280, 4720, 5260, 6130)


def prepare(root):
    rng = random.Random(121017)
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    rows = []
    for mode, frames in FRAMES.items():
        # Vary the device and value identically across all six semantic classes.
        for i in range(32):
            lamp = LAMPS[i % len(LAMPS)]
            raw = frames[(i // len(LAMPS) + i) % len(frames)].format(lamp=lamp, k=VALUES[(3*i+i//8) % len(VALUES)])
            state, question, options = kelvin_mode_question(raw, lamp)
            keys = list(options)
            rng.shuffle(keys)
            rows.append(dict(state=json.dumps(state, ensure_ascii=False), questions=[dict(
                kind="choice", question=question, options=[options[key] for key in keys], gold=keys.index(mode))]))
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows.extend(rng.sample(prior, 128))
    for row in rows:
        state = json.loads(row["state"])
        raw = state.get("员工原话") or state.get("用户原话")
        if not raw or raw in held:
            raise ValueError("Missing training request or overlap with frozen evaluation")
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    design = dict(steps=len(rows)//4, quantity_rows=192, rehearsal_rows=128, examples=len(rows),
                  no_overlap=True, held_texts=len(held), train=hashlib.sha256(train.read_bytes()).hexdigest())
    (root / "design.json").write_text(json.dumps(design), encoding="utf8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
