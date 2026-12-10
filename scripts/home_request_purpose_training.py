"""Synthetic pairs sharing the device command while changing the requested deliverable."""
import hashlib
import json
import random
from pathlib import Path

from home_room_request_purpose import purpose_question

OPERATIONS = (
    "把百叶帘停在{n}%", "将门廊灯的亮度升至{n}%", "熄灭用作展演的灯具", "给展示用的灯通电",
    "把墙板的背光关掉", "将桌上的两盏台灯都点亮", "闭合双路模块第一路触点", "断开样板间面板第二路",
)
LAMPS = ("绘图灯", "微光壁灯", "练琴台灯", "阅览灯", "门厅吊灯", "长桌灯")
# Every row has an operation, an explanation, a text deliverable, a hold and a rule.
FRAMES = (
    ("请照便笺上的话实际去做：{op}。", "如果我要{op}，应该从哪一步下手？", "给值班手册补上一行“{op}”。",
     "昨天想让你{op}，今天先作罢。", "设个每天收工就{op}的自动化。"),
    ("我需要现场真的变化。请{op}。", "替我讲讲{op}是怎样操作的。", "现在把“{op}”誊到卡片背面。",
     "等我再开口才{op}。", "将{op}设成有人进入时触发。"),
    ("写法不用解释，麻烦你{op}。", "我想弄明白{op}会带来什么效果。", "示范词条里请写“{op}，立刻执行”。",
     "原来说要{op}，先按兵不动。", "每天八点自动{op}，帮我建这个规则。"),
    ("“{op}”是这次给设备的指令，请照办。", "教新手如何{op}，把步骤说清楚。", "把参数举例里的句子改成：{op}。",
     "本轮请跳过{op}。", "只要探头检测到人，就触发{op}。给我存起来。"),
    ("文案已经定了，现在请你实际{op}。", "麻烦答疑：{op}具体要如何完成？", "现在交来的稿子只需这一句：{op}。",
     "暂缓{op}，恢复时间另议。", "让工作日的日落触发{op}。"),
    ("就为我落实这个要求吧：{op}。", "对‘{op}’的用法有什么建议？", "请将“{op}”改写成更客气的表达。",
     "取消计划中的{op}。", "帮我设好条件，下次开会时自动{op}。"),
    ("劳驾把现场调好，具体是{op}。", "要是我以后想{op}，怎么整？", "把“{op}”译成英文给我。",
     "这回不必{op}，先维持。", "请把{op}保存为离场联动。"),
    ("当作正式操作指令：{op}。", "请教一下{op}是否可行以及流程。", "我在做字幕，把下一句原样录下来：{op}。",
     "我还没定要不要{op}。", "设定夜班结束时执行{op}。"),
)
UNDO = (
    ("请把{lamp}的电源复原到它上次动作前。", "把时间上最靠近现在的那笔灯控撤掉。"),
    ("照着{lamp}自己的上笔回执还原。", "帮我回滚刚才实际做完的最后一项。"),
    ("把{lamp}之前的开关变更往回做一笔。", "撤的是全屋最近那次开关，不限哪盏。"),
    ("刚动过的{lamp}请退回原来的通断。", "看一下动作顺序，把排最后的那步撤了。"),
    ("麻烦撤掉加在{lamp}上的上一次通电或断电。", "最后生效的那次灯控，替我反着做回来。"),
    ("我想让{lamp}回到那条开关记录之前。", "按时间把刚刚完成的那次给我倒回去。"),
)
READS = ("看一下{lamp}现在是亮还是灭。", "告诉我现场有多少种设备。", "工作间测出来是多少勒克斯？",
         "双键面板的第二路现在通了吗？", "窗边的帘目前在哪个位置？", "给我读一下{lamp}当前亮度。")

def prepare(root):
    rng = random.Random(121016)
    rows = []
    def add(raw, label):
        state, question, options = purpose_question(raw)
        keys = list(options)
        rng.shuffle(keys)
        rows.append(dict(state=json.dumps(state, ensure_ascii=False), questions=[dict(
            kind="choice", question=question, options=[options[k] for k in keys], gold=keys.index(label))]))
    for i in range(48):
        op = OPERATIONS[i % len(OPERATIONS)].format(n=(14, 23, 36, 47, 68, 79)[i // 8])
        forms = FRAMES[(i % 8 + i // 8) % len(FRAMES)]
        lamp = LAMPS[i % len(LAMPS)]
        named, latest = UNDO[(i // 6 + i) % len(UNDO)]
        for form, label in zip(forms, ("operate", "help", "text", "hold", "rule")):
            add(form.format(op=op), label)
        add(named.format(lamp=lamp), "undo_named")
        add(latest, "undo_latest")
        add(READS[(i // 6 + i) % len(READS)].format(lamp=lamp), "read")
        # Include undo words in requests for help, prose and deferred work as well.
        if i % 3 == 0:
            embedded = named.format(lamp=lamp).rstrip("。")
            for form, label in zip(forms[1:4], ("help", "text", "hold")):
                add(form.format(op=embedded), label)
    new_count = len(rows)
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rows.extend(rng.sample(prior, 80))
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    for row in rows:
        state = json.loads(row["state"])
        raw = state.get("员工原话") or state.get("用户原话")
        if not raw or raw in held:
            raise ValueError("Training request missing or overlaps the frozen examples")
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    path = data / "train.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    design = dict(steps=len(rows)//4, purpose_rows=new_count, rehearsal_rows=80, examples=len(rows),
                  held_texts=len(held), no_overlap=True, train=hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(rows) == 512
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")

if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
