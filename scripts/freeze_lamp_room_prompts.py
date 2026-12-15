"""Freeze prompt-comparison cases, including held rooms absent from supplied training sets."""

import argparse
import hashlib
import json
from pathlib import Path

from home_target_score import digest


def new_cases():
    rooms = [
        (["窗边灯带1", "画框灯", "落地灯", "窗边灯带2"], "窗边灯带", "画框灯"),
        (["轨道灯1", "立柜灯", "阅读灯", "轨道灯2"], "轨道灯", "立柜灯"),
        (["展柜射灯1", "吸顶灯", "壁灯", "展柜射灯2"], "展柜射灯", "吸顶灯"),
    ]
    results = []
    for names, family, other in rooms:
        inputs = [
            (f"现在麻烦把这两盏{family}一并关了", "-..-"),
            (f"我只想让两盏{family}同时亮起来", "+..+"),
            (f"把{other}留在原状，余下的灯现在请全打开", "+.++"),
            (f"请让{other}保持现在的样子，其它灯一齐关", "-.--"),
            (f"{other}现在熄了，两个{family}却要亮", "+-.+"),
            (f"这些灯先不要点亮，{other}也维持原样", None),
            (f"请解释关掉两盏{family}会怎样", None),
            (f"先记下，等通知再熄{other}和其余照明", None),
        ]
        results.extend(dict(text=text, names=names, kind="new" if goal else "control",
                            suite="unseen", want=goal) for text, goal in inputs)
    return results


def freeze(previous, training_sets, focus_indices):
    seen = {c["text"] for c in previous}
    rooms = {tuple(sorted(c["names"])) for c in previous}
    for path in training_sets:
        for line in path.read_bytes().splitlines():
            state = json.loads(json.loads(line)["state"])
            seen.add(state["员工原话"])
            rooms.add(tuple(sorted(state["可直接开关的房间灯具"])))
    extra = new_cases()
    if any(c["text"] in seen or tuple(sorted(c["names"])) in rooms for c in extra):
        raise ValueError("New evaluation input or room appears in prior data")
    focus = list(focus_indices)
    if len(set(focus)) != len(focus) or any(i < 0 or i >= len(previous) for i in focus):
        raise ValueError("Invalid comparison subset")
    focus_set = set(focus)
    tasks = [[i, arm] for i in focus for arm in ("baseline", "catalog", "instructions", "combined")]
    tasks.extend([i, arm] for i in range(len(previous), len(previous) + len(extra))
                 for arm in ("baseline", "combined"))
    tasks.extend([i, "combined"] for i in range(len(previous)) if i not in focus_set)
    return previous + extra, tasks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--training", type=Path, required=True, nargs="+")
    p.add_argument("--focus", type=int, nargs=2, required=True, metavar=("START", "STOP"))
    args = p.parse_args()
    cases, tasks = freeze(json.loads(args.prior.read_bytes()), args.training, range(*args.focus))
    payload = json.dumps(cases, ensure_ascii=False).encode()
    manifest = {"cases": hashlib.sha256(payload).hexdigest(),
                "scorer": digest(Path(__file__).with_name("compare_lamp_room_prompts.py")), "tasks": tasks}
    with (args.out / "evaluation.private.json").open("xb") as out:
        out.write(payload)
    with (args.out / "design.json").open("x", encoding="utf8") as out:
        json.dump(manifest, out)
