"""Train on the requested deliverable when an utterance contains a device command."""
import hashlib
import json
import random
from pathlib import Path

from home_power_reference import requested_response_question
from home_room_curtain_position import curtain_delivery_question

# Each family has a real instruction, a request for words, and a deferred action.
FORMS = (
    ("执行卡片上的动作：「{op}」。", "打印一张卡片，内容为「{op}」。", "卡片上虽然写着「{op}」，等我签字再做。"),
    ("我要求现场马上{op}。", "给实习生念出「马上{op}」这条口令。", "暂停刚才提出的{op}。"),
    ("下面是给机器的命令，不用回复文字：{op}。", "用繁体誊写下文：{op}。", "暂存下一条操作，到排练时再{op}。"),
    ("照以下留言操作设备：{op}。", "把这段留言转换成英文：{op}。", "把留言中的{op}放到明天处理。"),
    ("请只改变设备开度，要求为{op}。", "标题要短一些，帮我改写‘{op}’。", "我还没确定要不要{op}，先保持。"),
    ("现在落实这条：{op}，让我看到实物变化。", "替我把‘{op}’加进演练台词，立刻交稿。", "请先将{op}加入待办，暂缓操作。"),
    ("我要实际操作，你现在{op}。", "报幕的时候要说「{op}」，请替我练读一遍。", "原先让你{op}这件事已撤回。"),
    ("照着引号去做：“{op}”。", "编辑只要一句文字，请原样回‘{op}’。", "如果下班有人值守，届时再{op}。"),
)
DEVICES = ("阅览间卷帘", "南窗遮阳帘", "画室窗帘", "门旁帘子")
PERCENTAGES = (11, 23, 37, 49, 53, 67, 79, 83)


def prepare(root):
    rng = random.Random(121014)
    rows = []
    phrases = set()
    for index in range(32):
        family = FORMS[index % len(FORMS)]
        goal = PERCENTAGES[(index % 8 + index // 8) % len(PERCENTAGES)]
        operation = f"把{DEVICES[index // 8]}的开度设为{goal}%"
        for label, form in zip(("move", "text", "wait"), family):
            raw = form.format(op=operation)
            phrases.add(raw)
            state, prompt, options = curtain_delivery_question(raw, goal)
            if index % 2 == 0:
                add_row(rows, rng, *requested_response_question(raw),
                        {"move": "act", "text": "explain", "wait": "hold"}[label])
            add_row(rows, rng, state, prompt, options, label)
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows.extend(rng.sample(prior, 48))
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    def raw_text(row):
        return json.loads(row["state"])["员工原话"]
    if len(phrases) != 96 or len(rows) != 192 or any(raw_text(row) in held for row in rows):
        raise ValueError("Unexpected count or overlap with evaluation")
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for name in ("validation", "test"):
        (data / (name + ".jsonl")).write_bytes(b"")
    design = dict(steps=48, examples=len(rows), deliverable_rows=96, intent_rows=48, rehearsal_rows=48,
                  held_texts=len(held), no_overlap=True, train=hashlib.sha256(train.read_bytes()).hexdigest())
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")


def add_row(rows, rng, state, prompt, options, label):
    keys = list(options)
    rng.shuffle(keys)
    rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
        {"kind": "choice", "question": prompt, "options": [options[k] for k in keys], "gold": keys.index(label)}]})


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
