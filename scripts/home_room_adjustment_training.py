"""Create a reproducible, synthetic comparison for execute, explain and defer."""
import hashlib
import json
import random
from pathlib import Path

from home_power_reference import requested_response_question

# Each row describes the same concrete change in three different speech acts.
PATTERNS = (
    ("请你{op}，就现在。", "要怎样才能{op}？", "先不必{op}，保持原样。"),
    ("不用讲解，替我{op}。", "有人能教我{op}的步骤吗？", "先打住，不要{op}。"),
    ("{op}，马上执行。", "若想{op}，该从哪儿开始？", "等通知以后再{op}。"),
    ("之前聊的是方法，这次就{op}。", "怎么{op}？", "本来准备{op}的，现在取消。"),
)
OPERATIONS = (
    "把北廊壁灯调暗到{p}%", "让橱柜照明亮到{p}%", "把吊灯色温降到{k}K",
    "把书房卷帘移到{p}%", "让会议室遮阳帘停在{p}%", "关闭门侧面板背光",
    "接通储物区面板第{c}路触点", "断开入口继电器第{c}路", "把窗边灯带色温提高到{k}K",
)
# Keep new test sentence families and values disjoint from training.
HELD = (
    ("色温灯2", "dim", "壁灯现在是55%，替我降成43%。", "要给壁灯从55%降成43%，具体该怎么办？", "壁灯降成43%先缓一缓。"),
    ("色温灯2", "brighten", "瞧得不清楚，把壁灯拉到78%吧。", "我想学的是怎样把壁灯拉到78%。", "别动，壁灯拉到78%的提议撤了。"),
    ("窗帘1", "position", "把办公室窗帘送到7%的位置，执行吧。", "培训时怎么示范把办公室窗帘送到7%的位置？", "把窗帘送到7%的事情留明天。"),
    ("开关面板1", "backlight_off", "眼睛有点晃，请熄掉开关面板1自带的背光。", "开关面板1自带的背光能怎么熄掉？", "开关面板1自带的背光先留着，之后决定。"),
)


def held_examples():
    for target, action, direct, explain, hold in HELD:
        for kind, text in (("new-command", direct), ("new-help", explain), ("new-hold", hold)):
            yield kind, text, target, action


def prepare(root):
    rng = random.Random(121019)
    rows = []
    for i in range(48):
        op = OPERATIONS[i % len(OPERATIONS)].format(p=(13, 28, 36, 62, 74, 86)[i % 6],
                                                    k=(2840, 3610, 4730, 5840)[i % 4], c=1 + i % 2)
        forms = PATTERNS[(i // len(OPERATIONS) + i) % len(PATTERNS)]
        for mode, pattern in zip(("act", "explain", "hold"), forms):
            state, question, options = requested_response_question(pattern.format(op=op))
            keys = list(options)
            rng.shuffle(keys)
            rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [{
                "kind": "choice", "question": question, "options": [options[k] for k in keys],
                "gold": keys.index(mode)}]})
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows.extend(rng.sample(prior, 48))
    rng.shuffle(rows)
    texts = {json.loads(row["state"])["员工原话"] for row in rows}
    held = set(json.loads((root / "held-texts.json").read_bytes())) | {t for _, t, _, _ in held_examples()}
    if texts & held or len(rows) != 192:
        raise ValueError("Training rows overlap the held evaluation or count differs")
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    design = dict(steps=48, examples=192, unique_texts=len(texts), no_overlap=True, adjustment_rows=144,
                  rehearsal_rows=48, train=hashlib.sha256(train.read_bytes()).hexdigest())
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
