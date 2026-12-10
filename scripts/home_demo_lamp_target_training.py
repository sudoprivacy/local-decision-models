"""Prepare a bounded comparison on choosing the lamp assigned the demo role."""
import hashlib
import json
import random
from pathlib import Path

from home_room_selection import select_room_action


LAMP_NAMES = ("廊角灯", "灰棚灯", "读谱灯", "竹架灯", "案前灯", "纸艺灯", "门楣灯", "画桌灯")
ROLE_REQUESTS = (
    "把本展区指定用来演示的灯点起来。", "请熄掉我们专做演示的那盏。", "麻烦开启登记成演示灯的灯具。",
    "请把承担演示用途的灯关掉。", "要亮的是本屋展示用的演示灯。", "演示用的那盏请断电，其余照旧。",
)
NAME_REQUESTS = ("请接通{lamp}的电源。", "让{lamp}暗下来，直接关闭电源。", "我说的是{lamp}，请亮起来。")
TARGET_QUESTION = "根据全室状态，应该针对哪台设备，还是需要其他处理？"


def make_rows(rng, index):
    names = rng.sample(LAMP_NAMES, rng.randint(2, 5))
    lamps = [dict(label=f"灯具{k + 1}", product_type=3, display_name=name, online=True,
                  state=dict(power=rng.choice([True, False]), brightness_percent=rng.randint(25, 100),
                             color_temperature_kelvin=rng.choice([3000, 4300, 5000])))
             for k, name in enumerate(names)]
    role, alternate = rng.sample(lamps, 2)
    sensor = dict(label="照度探头", product_type=138, online=True,
                  state=dict(illuminance_lux=52, motion_detected=False, occupancy=False))
    kind = index % 6
    if kind != 4:
        role["demo_lamp"] = True
    devices = lamps + ([sensor] if kind == 5 or rng.randrange(2) else [])
    rng.shuffle(devices)
    if kind == 3:
        raw = NAME_REQUESTS[index // 6 % len(NAME_REQUESTS)].format(lamp=alternate["display_name"])
        target = alternate["label"]
    elif kind == 5:
        raw = ("工作间光照读数是多少？", "查一下照度探头现在的读数。")[index // 6 % 2]
        target = sensor["label"]
    else:
        raw = ROLE_REQUESTS[(index // 6 + kind) % len(ROLE_REQUESTS)]
        target = None if kind == 4 else role["label"]

    rows = []

    def capture(state, question, options):
        if question != TARGET_QUESTION:
            return "keep", 0
        choice = target if target is not None else ("clarify" if "clarify" in options else None)
        keys = list(options)
        rows.append(dict(state=json.dumps(state, ensure_ascii=False), questions=[dict(
            kind="choice", question=question, options=list(options.values()), gold=keys.index(choice))]))
        return choice, 0

    room = dict(observed_at="2025-04-22T08:00:00+00:00", devices=devices)
    select_room_action(raw, room, capture, include_inventory=True, include_groups=False)
    if len(rows) != 2:
        raise ValueError("Expected inventory scope and device target from the actual scorer")
    return rows


def prepare(root):
    rng = random.Random(121015)
    generated = [row for index in range(72) for row in make_rows(rng, index)]
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows = generated + rng.sample(prior, 48)
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    for row in rows:
        state = json.loads(row["state"])
        raw = state.get("用户原话") or state.get("员工原话")
        if not raw or raw in held:
            raise ValueError("Missing user request or overlap with held-out text")
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    receipt = dict(steps=48, examples=len(rows), target_rows=len(generated), rehearsal_rows=48,
                   held_texts=len(held), no_overlap=True, train=hashlib.sha256(train.read_bytes()).hexdigest())
    (root / "design.json").write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
