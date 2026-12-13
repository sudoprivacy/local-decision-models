"""Generate synthetic full-contact-group training rows using the deployed scoring question."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from home_room_selection import select_power_group


ROOMS = ("小样间", "多媒体室", "备课厅", "实验间", "阅览角", "休息厅", "接待区", "工具房")
DEVICES = {13: ("开关面板", "墙面开关", "墙壁面板"), 7: ("双路继电器", "双路控制器", "继电器")}
UTTERANCES = {
    "close_contact": (
        "把{place}每台{kind}的输出全部闭合。", "{place}的{kind}有几块算几块，各路都接通。",
        "{place}所有{kind}都给我合上，所有通道一起。", "请让{place}整组{kind}上的触点无一例外都导通。",
        "{place}每个{kind}的每条线路都合闸。", "{place}这组{kind}全数打到接通，每一路都要。",
        "{place}里{kind}的输出全部置为闭合。", "现在恢复{place}所有{kind}各路的通路，全接上。",
    ),
    "open_contact": (
        "把{place}每台{kind}的输出全部断开。", "{place}的{kind}有几块算几块，各路都分断。",
        "{place}所有{kind}都给我分开，所有通道一起。", "请让{place}整组{kind}上的触点无一例外都断开。",
        "{place}每个{kind}的每条线路都拉闸。", "{place}这组{kind}全数打到断开，每一路都要。",
        "{place}里{kind}的输出全部置为分断。", "现在切断{place}所有{kind}各路的通路，全断开。",
    ),
    "partial": (
        "{place}所有{kind}各接通第一路，第二路留着。", "{place}的{kind}留一台不动，其余全合。",
        "{place}只合上一号{kind}的所有接点。", "{place}每台{kind}的一路接上二路断开。",
        "把{place}的{kind}第二通道都断开，一路照旧。", "{place}的{kind}除了门口那台，各路全接上。",
        "只要{place}其中两个{kind}的触点全部分断。", "把{place}的{kind}从第二个开始接通，首台保留。",
    ),
    "other": (
        "看看{place}的{kind}接点全都合上了吗？", "帮我把{place}的{kind}背光全关掉。",
        "{place}的{kind}各路都断开，顺手把台灯也打开。", "明早再给{place}每个{kind}的各路合闸。",
        "先别断开{place}所有{kind}的触点。", "教我怎么同时合上{place}每个{kind}。",
        "把{place}全屋线路都接通。", "{place}的{kind}和{other}全部接通。",
        "{place}所有{other}每一路都闭合。", "把{place}的输出指示灯熄掉，触点保留。",
    ),
}


def prepare(root):
    held = json.loads((root / "held.private.json").read_bytes())
    held_texts = {entry[1] for entry in held}
    rng = random.Random(121328)
    rows = []
    seen = set()
    counts = Counter()
    for index, place in enumerate(ROOMS):
        for kind, names in DEVICES.items():
            family = "panel" if kind == 13 else "relay"
            inventory = []
            for n in range(2 + index % 3):
                label = names[0] + str(n + 1)
                count = 1 if kind == 13 and n % 2 else 2
                inventory.append(dict(label=label, display_name=place + label, product_type=kind, online=True,
                                      state={"channel_power": {str(ch + 1): bool((ch + n) % 2) for ch in range(count)}}))
            rng.shuffle(inventory)
            for gold, patterns in UTTERANCES.items():
                for variant in range(5):
                    name = names[(index + variant) % len(names)]
                    pattern = patterns[(5 * index + variant) % len(patterns)]
                    raw = pattern.format(place=place, kind=name, other=DEVICES[7 if kind == 13 else 13][0])
                    if raw in held_texts:
                        raise ValueError("Training overlaps frozen evaluation")

                    def label_row(state, question, options):
                        if "unspecified" in options:
                            return family, 0
                        if set(options) != set(UTTERANCES):
                            raise ValueError("Unexpected contact scoring contract")
                        keys = list(options)
                        rng.shuffle(keys)
                        row = {"state": json.dumps(state, ensure_ascii=False),
                               "questions": [{"kind": "choice", "question": question,
                                              "options": [options[k] for k in keys], "gold": keys.index(gold)}]}
                        # The same words can be 'other' for either proposed class.
                        identity = (raw, state["设备类别"])
                        if identity in seen:
                            raise ValueError("Duplicate employee request and class")
                        seen.add(identity)
                        rows.append(row)
                        counts[gold] += 1
                        return gold, 0

                    select_power_group(raw, {"devices": inventory}, label_row, choose_contact=label_row)
    if dict(counts) != dict.fromkeys(UTTERANCES, 80):
        raise ValueError("Incomplete class balance")
    rng.shuffle(rows)
    folder = root / "data"
    folder.mkdir()
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    (folder / "train.jsonl").write_bytes(data)
    for split in ("validation", "test"):
        (folder / (split + ".jsonl")).write_bytes(b"")
    receipt = {"steps": 80, "examples": len(rows), "classes": dict(counts), "no_overlap": True,
               "train": hashlib.sha256(data).hexdigest(), "held": hashlib.sha256((root / "held.private.json").read_bytes()).hexdigest()}
    (root / "design.json").write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)

