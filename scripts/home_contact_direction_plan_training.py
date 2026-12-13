"""Build bounded synthetic direction and address examples. Evaluation fixtures are kept separate."""

import json
import random

from home_contact_direction_plan import address_options

SITES = ("前台", "门厅", "仓库", "茶室", "过道", "阅览区", "货架", "维修间", "后厨", "接待区", "小厅", "储藏室")
KINDS = ((13, "开关面板", "键控"), (7, "双路继电器", "输出器"))
CLOSE = ("现在闭合{target}的{ch}路触点。", "帮我接通{target}第{ch}路。", "{target}上第{ch}个输出合上。",
         "我需要{target}第{ch}路导通。", "让{target}通道{ch}闭合，其余照旧。")
OPEN = ("现在断开{target}的{ch}路触点。", "把{target}第{ch}路断掉。", "{target}上第{ch}个触点释放一下。",
        "请让{target}的第{ch}个输出断开。", "切断{target}通道{ch}，其余照旧。")
OTHER = ("{target}的第{ch}路通着吗？", "现在别闭合{target}第{ch}路。", "如何断开{target}第{ch}路？",
         "明天闭合{target}第{ch}路。", "记录原话：把{target}第{ch}路断开。", "把{target}和{second}的第一路一起闭合。",
         "接通{target}第{ch}路，再关掉{second}的背光。", "打开{target}的背光。",
         "断开{target}的第七路。", "请开灯，别碰{target}第{ch}路。")


def generate(held_texts, *, seed=721214):
    rng = random.Random(seed)
    seen = set(held_texts)
    rows = []
    while len(rows) < 320:
        i = len(rows)
        devices = []
        for site, sequence in zip(rng.sample(SITES, rng.randint(3, 6)), range(1, 7)):
            product_type, kind, alias = rng.choice(KINDS)
            count = 2 if product_type == 7 else rng.choice((1, 2))
            devices.append({"product_type": product_type, "label": f"{kind}{sequence}",
                            "display_name": f"{site}{alias}", "state": {"channel_power": {
                                str(ch): rng.choice((True, False)) for ch in range(1, count+1)}}})
        target, other = rng.sample(devices, 2)
        number = int(rng.choice(list(target["state"]["channel_power"])))
        label = target["label"]
        name = rng.choice((label, target["display_name"]))
        numeral = rng.choice((str(number), ("一", "二")[number-1]))
        menu_goal = i % 2 == 0
        # Half select an address, one quarter asks the opposite direction,
        # and one quarter is outside a single immediate contact operation.
        bin_ = i % 8
        requested = menu_goal if bin_ < 4 else not menu_goal
        templates = OTHER if bin_ >= 6 else CLOSE if requested else OPEN
        text = rng.choice(templates).format(target=name, second=other["display_name"], ch=numeral)
        if text in seen:
            continue
        seen.add(text)
        question, options = address_options(devices, menu_goal)
        gold = (label, number) if bin_ < 4 else None
        answers = list(options.values())
        rng.shuffle(answers)
        rows.append({"state": json.dumps({"员工原话": text}, ensure_ascii=False), "questions": [{
            "kind": "choice", "question": question, "options": answers, "gold": answers.index(options[gold])}]})
    rng.shuffle(rows)
    return rows
