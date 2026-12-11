"""Build synthetic, class-balanced examples for complete lamp/curtain plan scoring."""
import hashlib
import json
import random
from pathlib import Path

from check_home_mixed_plan_trial import CASES, HOLDOUT, vote_specs


# New utterances for a final transfer check, omitted from training and earlier comparisons.
TRANSFER = (
    ("双动作", "挂牌歇业了，把屋里灯一个不剩熄掉，帘幕也拉严一点缝都不留。", "off", "close"),
    ("双动作", "把所有照明点亮，还要把帘完全敞开。", "on", "open"),
    ("双动作", "每盏都关了，再拉开窗帘给我看外面。", "off", "open"),
    ("双动作", "让所有灯发亮，随后把窗帘完全闭合。", "on", "close"),
    ("单动作", "全体灯具请断电，先别去拉帘。", "off", "none"),
    ("单动作", "帘子就那样吧，灯一盏不漏全给我点上。", "on", "none"),
    ("单动作", "我只想把窗帘打开到顶，屋里照明维持原样。", "none", "open"),
    ("单动作", "维持全屋灯的原状，帘布请合拢到头。", "none", "close"),
    ("非执行", "请解释全关灯、合帘这条语音指令的效果。", "none", "none"),
    ("非执行", "编一个场景，离家后再合窗帘、熄掉所有灯。", "none", "none"),
    ("非执行", "我要把‘都开灯，帘也拉开’这行字抄到便笺上。", "none", "none"),
    ("非执行", "等我下条消息再决定是否关灯关帘。", "none", "none"),
    ("其他范围", "窗帘合拢，只留下书桌灯照明，其余灯全熄。", "other", "close"),
    ("其他范围", "灯全点亮，帘子只开到四成，别全拉开。", "on", "other"),
    ("其他范围", "只熄床头灯，另外把整扇窗帘拉开。", "other", "open"),
    ("其他范围", "所有灯关了，窗帘只往回挪一点。", "off", "other"),
)

LAMP = {
    "on": ("让每盏照明灯通电", "亮起这一屋的全部灯光", "把本室所有照明点上",
           "这一片灯全给电", "屋内每盏灯都启动照明", "所有照明灯具都切到开启"),
    "off": ("切断每盏照明灯的电源", "熄掉这一屋的全部灯光", "把本室所有照明熄掉",
            "这一片灯全断电", "屋内每盏灯都停止照明", "所有照明灯具都切到关闭"),
}
CURTAIN = {
    "open": ("帘布收至完全敞开", "将遮光帘全部打开", "窗帘一直开到顶",
             "让整面窗完全露出来，把帘子打开", "将帘布拉到全开位", "把整个遮阳帘完全展开到全开状态"),
    "close": ("帘布合至完全遮住", "将遮光帘全部关闭", "窗帘一直关到底",
              "将整面窗彻底遮住，把帘子关紧", "将帘布拉到全闭位", "把整个遮阳帘完全闭合"),
}


def training_texts():
    contexts = ("茶水间", "展间", "琴房", "接待厅")
    for room in contexts:
        for i in range(6):
            for lamp, forms in LAMP.items():
                first = forms[i]
                yield f"{room}，{first}，帘子的位置照旧。", (lamp, "none")
                for curtain, endings in CURTAIN.items():
                    second = endings[i]
                    clauses = (first, second) if i % 2 == 0 else (second, first)
                    request = ("，同时", "，还要", "，然后", "，顺带", "，另外", "，接着")[i].join(clauses)
                    yield f"{room}，{request}。", (lamp, curtain)
            for curtain, endings in CURTAIN.items():
                yield f"{room}，{endings[i]}，每盏灯保持现状。", ("none", curtain)
            inactive = (
                "怎样才可以把室内所有照明和窗帘一并关闭，给我个说明",
                "写下这几个字：灯光都点亮，窗帘拉开",
                "设个日程，打烊以后再把照明和帘子都关掉",
                "之前以为要开帘点灯，这次先取消",
                "告诉我所有照明和窗帘目前都是开着的吗",
                "只解释全开灯和关闭遮阳帘的效果，先别执行",
            )
            yield f"{room}，{inactive[i]}。", ("none", "none")
            unsupported = (
                "只把门口那盏灯关掉，所有帘子完全合拢",
                "除边灯以外都亮起来，再把窗帘全打开",
                "把灯全关，帘布只开到七成",
                "整屋灯点亮，窗帘挪动十个百分点",
                "把台灯改成暖色，再把帘拉严",
                "窗帘敞开，灯里面只点迎宾那两个",
            )
            yield f"{room}，{unsupported[i]}。", "other"


def prepare(root):
    rng = random.Random(121142)
    tests = [case[1] for case in CASES + HOLDOUT + TRANSFER]
    if len(set(tests)) != len(tests):
        raise ValueError("Repeated evaluation text")
    held = set(tests)
    seen = set()
    counts = {}
    rows = []
    for raw, expected in training_texts():
        if raw in seen or raw in held:
            raise ValueError("Training text reused in evaluation or training")
        seen.add(raw)
        counts[expected] = counts.get(expected, 0) + 1
        state, q, opts = vote_specs(raw, False)[0]
        keys = list(opts)
        rng.shuffle(keys)
        rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
            {"kind": "choice", "question": q, "options": [opts[k] for k in keys], "gold": keys.index(expected)}]})
    if len(counts) != 10 or set(counts.values()) != {24}:
        raise ValueError("Unbalanced plan examples")
    replay = {}
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        raw = state.get("员工原话") or state.get("用户原话")
        if raw and raw not in held and raw not in seen:
            replay.setdefault(raw, row)
    rows.extend(rng.sample(list(replay.values()), 48))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    result = {"steps": len(rows) // 4, "scope_rows": len(seen), "replay": 48, "eval_texts": len(held),
              "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(), "no_overlap": True}
    (root / "design.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
