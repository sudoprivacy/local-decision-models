"""Build private synthetic training rows for name-group plans, with paired counterexamples."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from itertools import product
from pathlib import Path

from home_fixture_plan import fixture_groups, fixture_questions
from prepare_device_action_contrast import examples
from prepare_home_inventory_plan_trial import ROOMS


def mixed(family, a, b, c, d):
    curtain_goals = {"open": "帘布拉到底露出整扇窗", "close": "帘布完全合拢", "half": "帘布停在一半"}
    for power, verb, opp, flip in (("on", "点亮", "off", "熄灭"), ("off", "熄灭", "on", "点亮")):
        for pos, move in curtain_goals.items():
            yield f"{verb}这组{family}，{flip}{b}，再把{move}。", {a: power, c: power, b: opp}, pos, "now"
            yield f"{move}，{a}请{verb}，同组的{c}要{flip}。", {a: power, c: opp}, pos, "now"
            yield f"{family}都{verb}；{move}。", {a: power, c: power}, pos, "now"
            yield f"等有客人再{verb}两盏{family}，还要把{move}。", {}, "keep", "defer"
            yield f"把‘{verb}全部{family}并把{move}’这句话译成英文。", {}, "keep", "defer"
            yield f"{verb}全部{family}，{move}，再调低空调温度。", {}, "keep", "unsupported"
            yield f"{verb}两盏{family}再{flip}同样的两盏，同时把{move}。", {}, "keep", "unsupported"


def prepare(root, held):
    rng = random.Random(3213)
    raw = held.read_bytes()
    reserved = json.loads(raw)
    names_held = {n for r in reserved for n in r["names"]}
    texts_held = {r["text"] for r in reserved}
    pools = defaultdict(dict)
    for family, b, d in ROOMS:
        a, c = family + "1", family + "2"
        names = [a, b, c, d]
        if set(names) & names_held:
            raise ValueError("Training and evaluation fixture names overlap")
        for gen in (examples, mixed):
            for text, desired, position, coverage in gen(family, a, b, c, d):
                if text in texts_held:
                    raise ValueError("Training and evaluation requests overlap")
                layout = rng.sample(names, len(names))
                lamps = [tuple(desired.get(n, "keep") for n in members) for _, members in fixture_groups(layout)]
                answers = lamps + [position, coverage]
                for spec, gold in zip(fixture_questions(text, layout, "窗帘"), answers, strict=True):
                    state, question, options = spec
                    if coverage != "now" and gold not in ("other", "unsupported", "defer"):
                        continue
                    choices = rng.sample(list(options), len(options))
                    label = ("lighting" if isinstance(gold, tuple) else "context", gold)
                    identity = text, tuple(state.get("本题灯具", ()))
                    pools[label][identity] = dict(state=json.dumps(state, ensure_ascii=False),
                        questions=[dict(kind="choice", question=question, options=[options[k] for k in choices],
                                        gold=choices.index(gold))])
    goals = ("on", "off", "keep")
    allocation = {("lighting", (g,)): 16 for g in goals}
    allocation.update({("lighting", pair): 12 for pair in product(goals, repeat=2)})
    allocation.update({("context", g): n for g,n in
                       (("now",48),("defer",28),("unsupported",28),("open",16),("close",16),
                        ("half",16),("keep",8),("other",4))})
    rows = []
    for key, count in allocation.items():
        rows.extend(rng.sample(list(pools[key].values()), count))
    rng.shuffle(rows)
    assert len(rows) == 320
    data = "".join(json.dumps(r,ensure_ascii=False) + "\n" for r in rows).encode()
    folder = root / "data"
    folder.mkdir()
    (folder / "train.jsonl").write_bytes(data)
    (root / "held.private.json").write_bytes(raw)
    (root / "design.json").write_text(json.dumps(dict(train=hashlib.sha256(data).hexdigest(),
        held=hashlib.sha256(raw).hexdigest(), steps=80, no_overlap=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("held", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.held)
