"""Matched synthetic requests for inventory, help and maintenance of the current state."""
import hashlib
import json
import random
from pathlib import Path

from home_room_request_purpose import purpose_question

# The same noun and room appear in every kind of request within a family.
# A label must depend on what the employee wants done with those words.
FAMILIES = (
    ("{room}能调的东西给我报一下就行", "怎么才能查出{room}能调的东西？",
     "给海报写上‘{room}能调的东西给我报一下’", "{room}的设备这会儿别盘了"),
    ("别动{room}里的开关，我只要它的完整名录", "想学怎么盘点{room}，把步骤说一下",
     "请校对这句‘列出{room}全部设备’", "{room}的名录先搁一下，待会我再叫你"),
    ("你手上能管{room}哪些物件？报给我", "在哪儿能找到查看{room}设备的教程？",
     "把‘你手上能管{room}哪些物件’改成书面语", "关于{room}能管哪些物件的问题先撤了"),
    ("{room}有哪些能连的，分项报给我听", "{room}清单里的‘已登记’怎么理解？",
     "把‘{room}有哪些能连的’翻译为日语", "先不用回我{room}连了啥"),
    ("我想知道{room}这边都接了什么，能看一眼吗", "如果要查看{room}接了什么，需要点哪个菜单？",
     "把‘查看{room}接了什么’填进示例栏", "不用看{room}接了啥，保持原样就行"),
    ("先给我{room}现在能控制的完整名单，其他事先别做", "给新来的同事讲讲怎么找{room}的完整名单",
     "替我润色‘给我{room}能控制的名单’这句", "先别列{room}的名单，改日再说"),
    ("{room}家底儿都有哪些？我要现场的名称", "盘点{room}设备时通常要注意什么？",
     "将‘{room}的家底儿’写在培训页标题里", "原先要盘点{room}，现在暂停"),
    ("{room}有什么可以操控的硬件？只读就好", "怎么在后台配置{room}的硬件清单？",
     "照抄：{room}有什么可以操控的硬件？", "这轮跳过{room}的硬件检查"),
)
ROOMS = ("阅览间", "茶水区", "画室", "走廊尽头", "洽谈区", "档案间")
LABELS = ("read", "help", "text", "hold")
# Independent wording families and rooms. These strings also stay out of replay.
TRANSFER = {
    "read": ("你到底管着哪几样东西，{room}那边的？", "我不打算动它们，念念{room}网关手里的设备名字",
             "把{room}这套接入设备一项项数给我听", "我好奇在{room}都能遥控些啥，查查现成的"),
    "help": ("{room}那个设备列表是怎么生成的？讲一下原理", "以后要翻{room}的清单该去哪一页？",
             "教我怎样问才能拿到{room}的名录", "介绍一下给{room}添加新设备的办法"),
    "hold": ("先不必给我查{room}了，到时候再提", "收回清点{room}的要求，这轮就到这",
             "{room}里的设备都先别碰，也暂时不用回报", "查清单这件事先压一压，{room}维持原状"),
    "text": ("帮我给按钮起个名字，它的用途是盘点{room}设备", "用法语写出‘{room}都装了些什么’",
             "把问{room}设备清单的那句话抄进会议纪要", "我在写对话，替我拟一句询问{room}设备的台词"),
    "operate": ("把{room}那几盏灯一道熄了", "把{room}里用来演示的灯点亮"),
    "undo_named": ("让{room}的壁灯回到它那次开关改动前的状态",),
    "undo_latest": ("麻烦把刚才在{room}实际执行的最后那笔灯控撤回去",),
    "rule": ("以后{room}每天打烊都熄灯，记成定时任务",),
}


def transfer():
    return [(template.format(room=room), label) for room in ("排练厅", "器材室")
            for label, templates in TRANSFER.items() for template in templates]


def example(text, label, rng):
    state, prompt, options = purpose_question(text)
    keys = list(options)
    rng.shuffle(keys)
    return {"state": json.dumps(state, ensure_ascii=False), "questions": [
        {"kind": "choice", "question": prompt, "options": [options[k] for k in keys], "gold": keys.index(label)}
    ]}


def utterance(row):
    state = json.loads(row["state"])
    return state.get("员工原话") or state["用户原话"]


def prepare(root):
    rng = random.Random(121124)
    holdout = transfer()
    frozen = set(json.loads((root / "held-texts.json").read_bytes())) | {raw for raw, _ in holdout}
    rows = [example(form.format(room=room), label, rng) for forms in FAMILIES for room in ROOMS
            for form, label in zip(forms, LABELS)]
    generated = {utterance(row) for row in rows}
    if len(generated) != len(rows) or generated & frozen:
        raise ValueError("New wording duplicates another example or a frozen request")
    prior = [json.loads(line) for line in (root / "parent-train.jsonl").read_bytes().splitlines()]
    rng.shuffle(prior)
    unique = {}
    for row in prior:
        raw = utterance(row)
        if raw not in frozen and raw not in generated:
            unique.setdefault(raw, row)
    replay = rng.sample(list(unique.values()), 64)
    rows.extend(replay)
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    path = data / "train.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "transfer.json").write_text(json.dumps(holdout, ensure_ascii=False), encoding="utf-8")
    design = dict(steps=len(rows) // 4, matched=len(generated), replay=len(replay), examples=len(rows),
                  transfer=len(holdout), held_texts=len(frozen), no_overlap=True,
                  train=hashlib.sha256(path.read_bytes()).hexdigest())
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
