"""Build balanced synthetic contrasts with separate room names and templates for evaluation."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from home_device_action_plan import questions
from prepare_home_inventory_plan_trial import ROOMS


def examples(family, a, b, c, d):
    light_sets = (
        ("全屋所有照明", (a, b, c, d)), (f"两盏{family}", (a, c)), (b, (b,)),
        (f"{b}和{d}", (b, d)), (f"除了{a}之外的灯", (b, c, d)),
        (f"{a}和{c}以外的照明", (b, d)), (f"{d}跟{a}", (d, a)),
    )
    curtain = {"open": "让帘子一路拉到全开", "close": "让遮光帘完全合严", "half": "帘布放在半开位置",
               "keep": "帘布按原样放着"}
    for direction, verb in (("off", "关掉"), ("on", "点亮")):
        for expr, targets in light_sets:
            lamps = dict.fromkeys(targets, direction)
            for pos, clause in curtain.items():
                yield f"{verb}{expr}，然后{clause}。", lamps, pos, "now"
                yield f"{clause}；{expr}也请{verb}。", lamps, pos, "now"
            yield f"{expr}就帮我{verb}吧。", lamps, "keep", "now"
            yield f"教我怎么{verb}{expr}。", {}, "keep", "defer"
            yield f"等展会结束再{verb}{expr}，并且把窗帘全部打开。", {}, "keep", "defer"
            yield f"把{expr}{verb}，顺便打开新风机。", {}, "keep", "unsupported"
            yield f"让{expr}{verb}，帘子再收十二厘米。", {}, "other", "unsupported"
        opposite = "on" if direction == "off" else "off"
        second = "点亮" if direction == "off" else "熄灭"
        yield f"{verb}{a}，{d}却要{second}，帘布照旧。", {a: direction, d: opposite}, "keep", "now"
        for pos, clause in curtain.items():
            if pos != "keep":
                yield f"别{verb}{a}或{c}，只要{clause}。", {}, pos, "now"
                yield f"只{clause}，所有照明都别碰。", {}, pos, "now"
    yield f"把{b}调成暖白色，再合拢窗帘。", {}, "close", "unsupported"
    yield f"现在{b}亮着吗？帘子是不是合上了？", {}, "keep", "defer"


def prepare(root, held_path):
    rng = random.Random(121308)
    held = json.loads(held_path.read_bytes())
    reserved = {row["text"] for row in held}
    reserved_names = {name for row in held for name in row["names"]}
    pools = defaultdict(dict)
    train_texts = set()
    for family, b, d in ROOMS:
        a, c = family + "1", family + "2"
        names = [a, b, c, d]
        if set(names) & reserved_names:
            raise ValueError("Evaluation lamp name reused")
        for raw, desired, pos, coverage in examples(family, *names):
            if raw in reserved:
                raise ValueError("Evaluation text reused")
            train_texts.add(raw)
            rng.shuffle(names)
            specs = questions(raw, names, "窗帘")
            keys = [("power", desired.get(n, "keep")) for n in names] + [("curtain", pos), ("coverage", coverage)]
            for (kind, gold), (state, prompt, options) in zip(keys, specs, strict=True):
                if coverage != "now" and kind != "coverage" and not (kind == "curtain" and gold == "other"):
                    continue
                choices = rng.sample(list(options), len(options))
                row = {"state": json.dumps(state, ensure_ascii=False), "questions": [
                    {"kind": "choice", "question": prompt, "options": [options[k] for k in choices],
                     "gold": choices.index(gold)}]}
                pools[kind, gold][(raw, state.get("待判断的单灯"))] = row
    allocation = {"power": {"on": 52, "off": 52, "keep": 52},
                  "curtain": {"open": 22, "close": 22, "half": 22, "keep": 22, "other": 4},
                  "coverage": {"now": 30, "defer": 21, "unsupported": 21}}
    rows = []
    for kind, counts in allocation.items():
        for gold, count in counts.items():
            rows.extend(rng.sample(list(pools[kind, gold].values()), count))
    rng.shuffle(rows)
    assert len(rows) == 320
    folder = root / "data"
    folder.mkdir()
    train = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    (folder / "train.jsonl").write_bytes(train)
    for split in ("test", "validation"):
        (folder / (split + ".jsonl")).write_bytes(b"")
    data = held_path.read_bytes()
    (root / "held.private.json").write_bytes(data)
    (root / "design.json").write_text(json.dumps(dict(
        train=hashlib.sha256(train).hexdigest(), held=hashlib.sha256(data).hexdigest(),
        steps=80, no_overlap=True, rooms=len(ROOMS), training_text_pool=len(train_texts), allocation=allocation)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("held", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.held)
