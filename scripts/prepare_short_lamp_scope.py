"""Add terse, balanced requests to the scope-readout experiment; freeze a separate short test."""
import argparse
import json
from pathlib import Path

from home_target_score import digest
from prepare_lamp_scope_readout import TRAIN_ROOMS

SHORT_ROOMS = (
    ("薄板灯", "纹样灯", "雾面灯", "磨砂灯"),
    ("中岛灯", "凹槽灯", "天幕灯", "挂架灯"),
    ("小景灯", "字牌灯", "错层灯", "石纹灯"),
)
GLOBAL_TRAIN = {
    False: (
        "一个灯也不许亮起来", "全部禁止点灯", "先别启灯", "别关灯了", "都别去开", "灯全别开",
        "不要点任何灯", "灯具暂勿关闭", "别往亮了开", "不准去开灯", "先不灭灯", "别去熄灯",
        "灯照旧", "一律保持", "灯态先留着", "一会再开", "等下全关", "开灯方法呢", "都关了吗",
        "查灯态", "说说怎么关", "到晚上再点灯", "记下：全开灯", "别动开关", "明早再亮",
    ),
    True: (
        "这就熄灯", "全屋点灯", "立即关全屋灯", "灯都点起来吧", "照明统统打开", "把灯一并熄掉",
        "别留着灯，关了", "别等，快开灯", "灯全部灭掉", "立刻开全屋灯", "屋灯全亮起来",
        "开灯，就现在", "熄灯，现在执行", "灯一个不落全开", "一个不漏全关灯", "灯全部开启",
        "让灯全灭", "一齐点灯", "现在全开照明", "全屋灯一起亮", "全开房间灯", "都点上吧",
        "不等了，全关灯", "别等了，灯全开", "别留灯，全关上",
    ),
}


def named_training(names):
    a, b, c, d = names
    for n in names:
        yield f"别点{n}", False
        yield f"{n}不要关", False
        yield f"查{n}亮没亮", False
        yield f"先开{n}", True
        yield f"把{n}关掉", True
        yield f"{n}立即点亮", True
    for text, value in (
        (f"别开{a}和{b}", False), (f"{c}和{d}别熄", False),
        (f"先别弄{b}，其他照旧", False), (f"等会点{c}", False),
        (f"教我怎么关{a}", False), (f"问问要不要熄{d}", False),
        (f"{d}改暖色", False), (f"打开{c}并调暖", False),
        (f"别点{a}，只关{b}", True), (f"别关{c}，开{d}", True),
        (f"{a}除外全部点亮", True), (f"只关{a}和{c}", True),
        (f"{b}熄，{d}亮", True), (f"别等了，熄{a}", True),
        (f"只留{a}不动，其他点上", True), (f"除了{c}全部熄掉", True),
    ):
        yield text, value


def short_held(names, room):
    a, b, c, d = names
    generic = [
        [("全都不许开", None), ("都先别熄", None), ("全屋的灯一齐开", "++++"), ("整屋熄灯", "----")],
        [("先别点任何一盏", None), ("别关任一盏灯", None), ("每盏一齐点亮", "++++"), ("灯全数关掉", "----")],
        [("照明一概别开", None), ("屋灯都别动", None), ("所有照明都点上", "++++"), ("熄掉屋内每盏灯", "----")],
    ][room]
    return generic + [
        (f"不要亮{b}", None), (f"{c}亮不亮？", None),
        (f"晚点开{a}", None), (f"要怎样才能关{d}？", None),
        (f"{a}改白光", None), (f"过会儿一起关{b}和{c}", None),
        (f"请点{c}", "..+."), (f"请熄{d}", "...-"),
        (f"留下{a}不动，其余熄掉", ".---"), (f"别关{b}，只熄{a}", "-..."),
        (f"点起{a}并熄掉{c}", "+.-."), (f"打开{b}和{d}", ".+.+"),
    ]


def extend(fit, held):
    new = [{"suite": "short_holdout", "kind": "power" if want else "control", "names": names, "text": text, "want": want}
           for i, names in enumerate(SHORT_ROOMS) for text, want in short_held(names, i)]
    archive_texts = {r["text"] for r in [*fit, *held]}
    if archive_texts.intersection(row["text"] for row in new):
        raise ValueError("New test shares exact text with earlier data")
    if {frozenset(n) for n in SHORT_ROOMS} & {frozenset(r["names"]) for r in [*fit, *held]}:
        raise ValueError("New room is not held out")
    seen = archive_texts | {r["text"] for r in new}
    result = list(fit)
    proposed = [(names, t, y) for names in TRAIN_ROOMS for t, y in named_training(names)]
    proposed.extend((TRAIN_ROOMS[i % len(TRAIN_ROOMS)], t, y) for y, rows in GLOBAL_TRAIN.items() for i, t in enumerate(rows))
    for names, text, value in proposed:
        if text not in seen:
            result.append({"names": names, "text": text, "immediate_power": value})
            seen.add(text)
    return result, held + new


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    historical = json.loads((args.previous / "held.private.json").read_bytes())
    rows, held = extend(json.loads((args.previous / "fit.private.json").read_bytes()), historical)
    spec = {"original_count": len(historical), "ridge": 0.25, "threshold": 0.0}
    for key, data in (("fit", rows), ("held", held)):
        target = args.out / (key + ".private.json")
        with target.open("xb") as f:
            f.write(json.dumps(data, ensure_ascii=False).encode("utf8"))
        spec[key] = digest(target)
    with (args.out / "design.json").open("x", encoding="utf8") as f:
        json.dump(spec, f)
