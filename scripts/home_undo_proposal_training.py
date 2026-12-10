"""Synthetic contrast for an explicit power command, undoing an operation, or asking about it."""
import hashlib
import json
import random
from pathlib import Path

from home_power_proposal import PROPOSALS, proposal_question
from home_undo_contrast_training import TRAIN_NAMES


FORMS = (
    ("把{a}先前执行的通断退一笔", "恢复这一屋最新那笔开关的原状",
     "将{a}的供电置为开", "将{a}的供电置为关"),
    ("撤掉刚才对{a}执行的送电", "把最后一次开灯或关灯反过来",
     "直接接通{a}", "直接断掉{a}的电源"),
    ("反做{a}最近的断电变更", "回到上一个电源操作发生以前",
     "让{a}亮着", "让{a}熄掉"),
    ("给{a}恢复到最后那条开关记录的前态", "逆转时间线上末笔通断动作",
     "现在把{a}打开", "现在把{a}关闭"),
    ("请撤回给{a}上电的那一步", "把刚刚那回灯具变更倒回去",
     "使{a}保持通电", "使{a}保持断电"),
    ("把{a}上一次关掉这件事取消", "撤走这一屋刚完成的最后一次切换",
     "给{a}送电", "把{a}关掉"),
    ("替我回滚{a}有记录的上一笔开关", "还原刚刚执行的那笔灯控",
     "无需追溯，打开{a}", "无需追溯，关闭{a}"),
    ("还原上回让{a}变亮的那次设置", "按时间把末尾那次电源变更撤掉",
     "替我把{a}点亮", "替我把{a}熄灭"),
)
DO = ("{op}。", "麻烦你现在{op}。", "我刚才问了操作说明，这一次确定要你{op}。",
      "如果已经准备好就现在执行：{op}，我确认。")
ASK = ("怎么才能{op}？", "给我演示一下该怎么说「{op}」，只写说法。",
       "我想知道{op}要满足哪些条件。", "如果我说想{op}，一般会发生什么？",
       "能否教我{op}的办法？", "请概括「{op}」这句在让人做什么。")
WAIT = ("先别{op}。", "有人提议{op}，我还没决定。", "就这样吧，算了，先不用{op}。",
        "等到通知再{op}，此刻照旧。", "并非让你现在{op}。", "如果明天还有需要，到时候再{op}。")

# These families have a separate vocabulary and are frozen before training.
FRESH = {
    "review_restore": ("撤销刚才的开灯", "把之前弄亮{a}的动作往回做。", "我要取消刚才那次关闭{a}的处理。",
                       "开还是关看记录，把最晚的那条反着做回来。"),
    "turn_on": ("{a}此刻请亮起来，和昨天什么状态无关。", "原先的关灯指令不用管，现给{a}上电。"),
    "turn_off": ("关上{a}就完事，别替我回滚。", "这会儿请灭了{a}，此前怎么开的不重要。"),
    "answer": ("怎么撤销刚才的开灯", "能告诉我，怎样取消把{a}弄亮的那一步？",
               "培训用的例句是「请关掉{a}」，解释给新人听。", "把前一回断电撤了会是开还是关？"),
    "wait": ("那个恢复{a}的事情先搁置。", "有可能要熄掉{a}，我再想想。"),
}


def frozen_examples():
    return [(template.format(a=name), kind) for kind, forms in FRESH.items() for template in forms
            for name in (("星河落地灯", "铅笔台灯") if "{a}" in template else ("",))]


def build(prior, held, seed=121011):
    rng = random.Random(seed)
    rows = []
    for i in range(32):
        name = rng.choice(TRAIN_NAMES)
        undo_named, undo_last, on, off = [f.format(a=name) for f in FORMS[i % len(FORMS)]]
        operations = (undo_named, undo_last, on, off)
        examples = [(DO[i // 8].format(op=op), gold)
                    for op, gold in zip(operations, ("review_restore", "review_restore", "turn_on", "turn_off"), strict=True)]
        examples += [(ASK[i % len(ASK)].format(op=operations[i % 4]), "answer"),
                     (WAIT[i % len(WAIT)].format(op=operations[(i + 2) % 4]), "wait")]
        for raw, kind in examples:
            for action in PROPOSALS:
                state, question, options = proposal_question(raw, action)
                choices = list(options)
                rng.shuffle(choices)
                gold = ("match" if action == kind else "different") if kind in PROPOSALS else kind
                rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [{
                    "kind": "choice", "question": question, "options": [options[k] for k in choices],
                    "gold": choices.index(gold),
                }]})
    rows.extend(rng.sample(prior, 128))
    rng.shuffle(rows)
    texts = {json.loads(row["state"])["员工原话"] for row in rows}
    if len(rows) != 704 or not texts.isdisjoint(held):
        raise ValueError("Unexpected row count or overlap with evaluation inputs")
    return rows, len(texts)


def prepare(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    held = {r["text"] for r in read("blind")} | {text for text, _ in frozen_examples()}
    for name in ("fresh-language", "additional", "counterfactual", "unseen", "minimal", "transfer",
                 "specificity", "politeness", "mentions", "fresh-scope"):
        held.update(row[1] for row in read(name))
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows, unique = build(prior, held)
    data = root / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.jsonl"
    train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "design.json").write_text(json.dumps({"steps": 176, "examples": len(rows), "unique_texts": unique,
        "proposal_rows": 576, "rehearsal_rows": 128, "no_overlap": True,
        "train": hashlib.sha256(train.read_bytes()).hexdigest(),
        "held": hashlib.sha256(json.dumps(frozen_examples(), ensure_ascii=False).encode()).hexdigest()}), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
