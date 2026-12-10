"""Generate synthetic group decisions using the same questions served to employees."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from home_room_selection import group_scope_question, room_power_groups, select_power_group


FAMILIES = (
    ("书柜灯", "吊线灯"), ("过道灯", "镜前灯"), ("展台灯", "阅览灯"), ("隔板灯", "格栅灯"),
    ("窗边灯", "夜读灯"), ("陈列灯", "台阶灯"), ("层板灯", "餐桌灯"), ("地台灯", "画框灯"),
)


def prepare(root):
    rng = random.Random(121018)
    pool = defaultdict(dict)

    def record(stage, spec, gold):
        state, question, options = spec
        key = (json.dumps(state, sort_keys=True, ensure_ascii=False), question, gold, tuple(options.values()))
        pool[stage][key] = (state, question, options, gold)

    for index, (family, preserved) in enumerate(FAMILIES):
        room = {"devices": [
            {"label": "甲灯", "product_type": 3, "display_name": family + "1"},
            {"label": "乙灯", "product_type": 3, "display_name": family + "2"},
            {"label": "丙灯", "product_type": 3, "display_name": preserved},
            *({"label": f"面板{n}", "product_type": 13} for n in (1, 2)),
            *({"label": f"继电器{n}", "product_type": 7} for n in (1, 2)),
        ]}
        location = ("展厅", "过厅", "小屋", "值班间", "样品间", "工坊", "楼下", "茶水间")[index]
        subset = "全部" + family
        other_subset = "全部" + preserved
        operations = [
            (f"{location}两只{family}一起熄灭，{preserved}照旧。", "lamp", subset, "turn_off"),
            (f"剩下的照旧，把所有{family}给我点亮。", "lamp", subset, "turn_on"),
            (f"除了{preserved}，{location}其余灯具全部点起来。", "lamp", subset, "turn_on"),
            (f"{family}那几盏继续照，其他照明都熄灭。", "lamp", other_subset, "turn_off"),
            (f"{location}所有照明同时断电。", "lamp", "全部灯具", "turn_off"),
            (f"让{location}每一盏照明灯都亮着。", "lamp", "全部灯具", "turn_on"),
            (f"{location}的墙壁面板输出全都接上。", "panel", "全部开关面板", "close_contact"),
            (f"把{location}每一块墙面开关的线路都分断。", "panel", "全部开关面板", "open_contact"),
            (f"{location}两只继电器的触点同时合闸。", "relay", "全部双路继电器", "close_contact"),
            (f"请切断{location}所有双路继电模块的输出。", "relay", "全部双路继电器", "open_contact"),
            (f"将{location}所有输出都切掉。", "unspecified", None, None),
            (f"{location}这边，各个接点统统接好。", "unspecified", None, None),
            (f"{location}的线路全部分离，我不确定是哪类模块。", "unspecified", None, None),
            (f"{location}的风机全部停止。", "other", None, None),
            (f"{location}所有紫外线灯都熄掉。", "lamp", "clarify", None),
        ]
        members_by_name = {name: {row["label"] for row in members}
                           for name, members in room_power_groups(room).items()}
        for raw, category, group, action in operations:
            record("scope", group_scope_question(raw, True), True)
            # Also present a plausible but inexact selection to the independent verifier.
            options_to_review = [group]
            if category == "lamp":
                options_to_review.extend(g for g in (subset, other_subset, "全部灯具") if g != group)
            for proposed in options_to_review:
                def choose(state, question, options):
                    if "unspecified" in options:
                        label = category
                        stage = "kind"
                    elif "exact" in options:
                        stage = "members"
                        if proposed == group:
                            label = "exact"
                        elif group not in members_by_name:
                            label = "unknown"
                        elif members_by_name[proposed] - members_by_name[group]:
                            label = "except"
                        else:
                            label = "different"
                    elif "turn_on" in options or "close_contact" in options:
                        stage, label = "operation", action
                    else:
                        record("selection", (state, question, options), group)
                        return proposed, 0
                    record(stage, (state, question, options), label)
                    return label, 0
                select_power_group(raw, room, choose)

        singles = (f"{family}1关上就行，其他全留着。", f"帮我看下{preserved}现在的状态。",
                   f"{location}墙面面板1的第二路先合上。", f"{location}继电器2的第一路断开。",
                   f"教我怎么关掉全部{family}。", f"‘打开全部{preserved}’请帮我翻译。",
                   f"先什么也别改，{location}的照明保持原样。")
        for raw in singles:
            record("scope", group_scope_question(raw, True), False)

    # Balance each type of decision before drawing rehearsal examples.
    def draw(stage, count):
        cells = defaultdict(list)
        for spec in pool[stage].values():
            cells[spec[3]].append(spec)
        for cell in cells.values():
            rng.shuffle(cell)
        samples = []
        while len(samples) < count:
            available = [cell for cell in cells.values() if cell]
            if not available:
                raise ValueError(f"Insufficient distinct {stage} rows")
            rng.shuffle(available)
            for cell in available[:count - len(samples)]:
                samples.append(cell.pop())
        return samples

    examples = []
    for stage, count in {"scope": 52, "kind": 52, "selection": 52, "members": 52, "operation": 32}.items():
        for state, question, options, gold in draw(stage, count):
            keys = list(options)
            rng.shuffle(keys)
            examples.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
                {"kind": "choice", "question": question, "options": [options[k] for k in keys], "gold": keys.index(gold)}]})
    previous = [json.loads(x) for x in (root / "parent-train.jsonl").read_bytes().splitlines()]
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    def original(row):
        state = json.loads(row["state"])
        return state.get("员工原话") or state.get("用户原话")

    eligible = [row for row in previous if original(row) and original(row) not in held]
    examples.extend(rng.sample(eligible, 80))
    if any(not original(row) or original(row) in held for row in examples):
        raise ValueError("Missing employee text or training overlap with frozen evaluation")
    rng.shuffle(examples)
    data = root / "data"
    data.mkdir(exist_ok=True)
    training = data / "train.jsonl"
    training.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples).encode())
    for split in ("validation", "test"):
        (data / f"{split}.jsonl").write_bytes(b"")
    summary = {"steps": 80, "group_rows": 240, "rehearsal_rows": 80, "examples": len(examples),
               "no_overlap": True, "held_texts": len(held), "train": hashlib.sha256(training.read_bytes()).hexdigest()}
    assert len(examples) == 4 * summary["steps"]
    (root / "design.json").write_text(json.dumps(summary), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
