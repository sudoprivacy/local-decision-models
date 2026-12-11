"""Prepare an offline ms-swift contrast for the scope of a lamp power/temperature request."""

import hashlib
import json
import random
from pathlib import Path


OPTIONS = {
    "both": "现在打开同一盏灯，并把它的最终色温设到指定值",
    "scalar": "现在只设一盏灯的最终色温，保持电源原样",
    "power": "现在只改变灯的电源，温度只是说明或原有设置",
    "delta": "温度数字是增减量，不能当作设定后的读数",
    "mixed": "设备不是同一盏、要操作多盏灯，或最终目标尚未确定",
    "passive": "查状态、问用法、转述、撤销、以后执行或暂缓操作",
}


def scope_question(raw, lamps):
    return ({"员工原话": raw, "本次房间灯具": list(lamps)},
            "看完整句，员工对电源和色温分别要求怎么处理？", OPTIONS)


# Match names, room order and Kelvin values across the alternatives.
TRAIN = {
    "both": ("给{a}供电，同时让灯光停在{k}K", "{a}要亮，把色温也定到{k}K",
             "色温用{k}K，顺手点亮{a}", "把{a}从关变开，开好后调成{k}K"),
    "scalar": ("只把{a}的色温选成{k}K", "{a}的开关照旧，色温请用{k}K",
               "将{a}的色温设为{k}K即可", "{a}用{k}K的色温，不要动它电源"),
    "power": ("把{a}通上电，色温沿用当前的{k}K", "开启那盏{k}K的{a}，温度照旧",
              "{a}现在的{k}K很合适，只替我开电源", "不管温度是不是{k}K，请只打开{a}"),
    "delta": ("开一下{a}，让色温再增加{k}K", "{a}相比原数少{k}K，再把灯打开",
              "给{a}加上{k}K，注意是增量", "点亮{a}后把它当前的色温减去{k}K"),
    "mixed": ("{a}打开，{b}改为{k}K", "让{a}和{b}一起亮，都设{k}K",
              "点亮{a}，色温要不要用{k}K还没定", "先开{b}，色温{k}K说的是{a}"),
    "passive": ("明早再给{a}通电调到{k}K", "把‘点亮{a}同时选{k}K’抄在纸上",
                "你能讲解怎样打开{a}再设置{k}K吗", "收回刚才打开{a}调{k}K的要求"),
}

# Wording families, fixture names and numerical values are held out together.
TRANSFER = {
    "both": ("{a}帮忙亮起来吧，光色我选{k}K", "我要亮着的{a}，最后读数{k}K"),
    "scalar": ("电门维持现状，{a}改到{k}K就行", "{a}光色换成{k}K，其余别碰"),
    "power": ("{a}的{k}K不用重新设，只给它送电", "给那盏叫{a}的点上，{k}K原封不动"),
    "delta": ("给{a}亮起来，色温在原先基础上多{k}K", "{a}升温幅度要{k}K"),
    "mixed": ("要亮的是{a}，要设{k}K的是{b}", "两个都开，{a}和{b}的颜色都用{k}K"),
    "passive": ("帮同事解释怎样让{a}亮起来再设成{k}K", "{a}前面那笔点亮并用{k}K的操作我要撤回"),
}


def examples(patterns, fixtures):
    for index, (a, b, k) in enumerate(fixtures):
        lamps = (a, b) if index % 2 == 0 else (b, a)
        for label, forms in patterns.items():
            for form in forms:
                yield form.format(a=a, b=b, k=k), lamps, label


def prepare(root):
    rng = random.Random(121131)
    names = ("阅谱灯", "展柜灯", "画架灯", "镜台灯", "书廊灯", "灶台灯", "长案灯", "茶柜灯")
    values = (2810, 3140, 3380, 3850, 4270, 4880, 5340, 6080)
    fixtures = [(a, names[(i + 3) % len(names)], values[i]) for i, a in enumerate(names)]
    transfer = list(examples(TRANSFER, (("展厅西灯", "前台暖灯", 3780), ("走道辅灯", "画室灯", 5010))))
    held = {r[0] for r in transfer} | set(json.loads((root / "held-texts.json").read_bytes()))
    rows = []
    seen = set()
    for raw, lamps, label in examples(TRAIN, fixtures):
        if raw in seen or raw in held:
            raise ValueError("Repeated training input or held-out wording")
        seen.add(raw)
        state, question, opts = scope_question(raw, lamps)
        keys = list(opts)
        rng.shuffle(keys)
        rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
            {"kind": "choice", "question": question, "options": [opts[k] for k in keys], "gold": keys.index(label)}]})
    rehearsal = {}
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        raw = state.get("员工原话") or state.get("用户原话")
        if raw and raw not in held and raw not in seen:
            rehearsal.setdefault(raw, row)
    rows.extend(rng.sample(list(rehearsal.values()), 64))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for name in ("validation", "test"):
        (data / (name + ".jsonl")).write_bytes(b"")
    (root / "transfer.json").write_text(json.dumps(transfer, ensure_ascii=False), encoding="utf-8")
    (root / "design.json").write_text(json.dumps(dict(steps=len(rows)//4, classes=len(TRAIN), scope_rows=len(seen),
        rehearsal=64, transfer=len(transfer), train_sha256=hashlib.sha256(train.read_bytes()).hexdigest(), no_overlap=True)))


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
