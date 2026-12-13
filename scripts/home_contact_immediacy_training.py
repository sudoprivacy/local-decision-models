"""Synthesize matched immediate and non-immediate requests with varied word order."""

import json
import random

from home_contact_immediacy import QUESTION, OPTIONS

NAMES = ("北廊控制器", "储物间端子板", "后厨面板", "设备间继电器", "东侧按钮盒", "青竹开关组",
         "控制柜A", "键盘乙", "开关面板7", "接点模块丁", "双路继电器9", "茶水台输出板")
FRONT = ("现在{v}{a}的{c}。", "麻烦{v}{a}{c}。", "先把{a}的{c}{v}，其他不用动。", "帮我{v}{a}上面的{c}。")
TOPIC = ("{a}这边的{c}，麻烦{v}。", "{a}的{c}现在请{v}一下。", "{a}，{c}给我{v}。", "{a}上面的{c}需要{v}。")
WRAP = ("听到的原话是「{cmd}」，请按原文录入。", "帮我将这段指令翻译成英语：{cmd}", "要是我说“{cmd}”会怎样？",
        "先别执行这条：{cmd}", "明天开门时再执行：{cmd}", "示范一下该怎样说，不要动设备：{cmd}",
        "{a}的{c}是接通还是断开的？", "把{b}也一起切换：{cmd}", "只开{a}的背光，{c}不用动。", "该{v}的是灯，{a}的{c}保持原样。")


def generate(held_texts, *, seed=731214):
    rng = random.Random(seed)
    rows = []
    seen = set(held_texts)
    while len(rows) < 320:
        i = len(rows)
        a, b = rng.sample(NAMES, 2)
        verb = rng.choice(("闭合", "接通", "合上") if i % 2 else ("断开", "分断", "切断"))
        n = rng.choice(("1", "2", "一", "二"))
        channel = rng.choice(("第{}路触点", "{}号输出", "{}路", "通道{}", "第{}个接点")).format(n)
        command = rng.choice(TOPIC if i % 4 < 2 else FRONT).format(a=a, c=channel, v=verb)
        positive = i % 8 < 4
        text = command if positive else rng.choice(WRAP).format(cmd=command, a=a, b=b, c=channel, v=verb)
        if text in seen:
            continue
        seen.add(text)
        answers = list(OPTIONS.values())
        rng.shuffle(answers)
        rows.append({"state": json.dumps({"员工原话": text}, ensure_ascii=False), "questions": [{
            "kind": "choice", "question": QUESTION, "options": answers, "gold": answers.index(OPTIONS[positive])}]})
    rng.shuffle(rows)
    return rows
