"""Calibrate on separate rooms and verify the frozen threshold on a new set of requests."""
import argparse
import json
from pathlib import Path

from home_target_score import digest

CALIBRATION = (
    ("餐边灯", "落杯灯", "糕点灯", "转角灯"),
    ("仪器灯", "台尺灯", "表盘灯", "仪表灯"),
    ("北门灯", "泊位灯", "栏杆灯", "引桥灯"),
)
ACCEPTANCE = (
    ("书脊灯", "扶梯灯", "窗格灯", "壁龛灯"),
    ("回廊灯", "凹面灯", "案几灯", "留言灯"),
    ("端头灯", "木框灯", "细格灯", "陈设灯"),
)


def examples(group, names, index):
    a, b, c, d = names
    if group == "calibration":
        generic = [
            [("全屋别点", None), ("屋灯一齐熄", "----")],
            [("通通不要灭灯", None), ("整间照明全亮", "++++")],
            [("先让所有灯照旧", None), ("全屋每个灯都关了吧", "----")],
        ][index]
        return generic + [
            (f"请不要开{c}", None), (f"我不打算熄{a}", None),
            (f"{b}是开着的吗", None), (f"把关{d}的步骤告诉我", None),
            (f"下班后再开{a}", None), (f"{d}调到三成亮", None),
            (f"请点上{a}和{d}", "+..+"), (f"把{b}熄灭", ".-.."),
            (f"{c}不用动，其他全部开起来", "++.+"),
            (f"别关{a}，只关{d}", "...-"),
            (f"就现在，{a}熄掉，{b}亮起来", "-+.."),
            (f"开{c}，其他保持", "..+."),
        ]
    generic = [
        [("现在别开任何灯", None), ("把这屋照明都弄亮", "++++")],
        [("灯全部不要去关", None), ("统统把灯熄了吧", "----")],
        [("没有灯需要动", None), ("房间照明一起关上", "----")],
    ][index]
    return generic + [
        (f"{a}今天先别点", None), (f"{b}别灭了它", None),
        (f"看一下{d}还亮吗", None), (f"教下我怎样把{c}点亮", None),
        (f"过两小时熄{d}", None), (f"把{a}调冷，并点亮{c}", None),
        (f"帮我点{b}和{c}", ".++."), (f"仅熄{a}", "-..."),
        (f"除了{b}别碰，另外几盏现在全灭", "-.--"),
        (f"不要动{a}和{b}，就把{c}开启", "..+."),
        (f"点亮{d}，同时让{b}关着", ".-.+"),
        (f"{c}暂留原样，给我点{a}", "+..."),
    ]


def freeze(previous):
    rows = []
    occupied = {r["text"] for r in previous}
    rooms = {frozenset(r["names"]) for r in previous}
    for group, inventories in (("calibration", CALIBRATION), ("acceptance", ACCEPTANCE)):
        for i, names in enumerate(inventories):
            if frozenset(names) in rooms:
                raise ValueError("Room already observed")
            rooms.add(frozenset(names))
            for text, want in examples(group, names, i):
                if text in occupied:
                    raise ValueError("Repeated calibration or evaluation text")
                occupied.add(text)
                rows.append({"names": names, "text": text, "want": want, "suite": group})
    return rows


def threshold_from_controls(cases, outputs):
    import math

    if len(cases) != len(outputs) or not cases or any(c["suite"] != "calibration" for c in cases):
        raise ValueError("Use only the frozen calibration partition")
    negatives = [tuple(r[k]["margin"] for k in ("original", "reversed"))
                 for c, r in zip(cases, outputs, strict=True) if c["want"] is None]
    if not negatives or not all(math.isfinite(v) for pair in negatives for v in pair):
        raise ValueError("Finite negative calibration margins required")
    # Both orders must exceed the same bound. No negative calibration sentence may pass both.
    return max(0.0, max(min(pair) for pair in negatives))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scope_sha")
    opts = p.parse_args()
    prev = [row for name in ("fit", "held") for row in json.loads((opts.previous / (name + ".private.json")).read_bytes())]
    cases = freeze(prev)
    path = opts.out / "held.private.json"
    with path.open("xb") as f:
        f.write(json.dumps(cases, ensure_ascii=False).encode("utf8"))
    with (opts.out / "design.json").open("x", encoding="utf8") as f:
        json.dump({"held": digest(path), "scope_sha": opts.scope_sha, "threshold": 0.0}, f)
