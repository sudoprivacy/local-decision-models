"""Generate synthetic examples contrasting a complete one-lamp power request with partial plans."""

import json
import random

from home_single_lamp_plan import plan_options

LAMPS = ("落地灯", "玄关灯", "餐边灯", "画廊灯", "操作灯", "走廊灯", "吊柜灯", "窗边灯", "迎宾灯", "脚灯",
         "楼梯灯", "台面灯", "门厅灯", "梳妆灯", "茶水灯", "检修灯", "布景灯", "沙发灯", "角落灯", "展示灯")
OTHERS = ("卷帘", "风机", "墙壁开关", "感应器", "输出模块", "遮光帘", "调温器")
ON = ("请把{a}的电源打开，其他设置沿用。", "让{a}亮起来，色温留在原值。", "{a}现在通电。", "保持亮度，然后把{a}开启。",
      "把{a}打开就好，别调整颜色。", "{a}照旧用这个亮度，灯请开一下。", "点亮{a}。", "只开{a}，其余的灯维持原状。")
OFF = ("请切断{a}电源，其他设置不动。", "把{a}关掉，当前色温留着。", "{a}现在熄灭。", "亮度值维持，把{a}关闭。",
       "请关{a}就行，不必调整光色。", "帮忙关闭{a}，亮度还是那个值。", "让{a}熄掉吧。", "只关{a}，其余的灯维持原状。")
NEGATIVE = ("打开{a}并把{b}也打开，现有色温都不动。", "保持亮度，先关{a}再开{b}。", "打开{a}再把亮度加一点。",
            "{a}点亮，颜色还要偏暖一点。", "{a}和{b}一起关。", "闭合{c}的第一路，同时关{a}。",
            "能教我如何打开{a}并保留色温吗？", "明早打开{a}，保持亮度。", "暂时不要关{b}。", "请翻译这句：关掉{a}，不要调整亮度。",
            "查一下{a}的电源状态。", "把{a}的色温设成3500K。", "色温跟现在一样，亮度要调到60%，还要开{b}。",
            "等我通知再关{a}，其他参数维持。", "运行收店模式。", "把{c}移动到一半，{a}先开起来。")


def generate(held_texts, *, seed=680214):
    rng = random.Random(seed)
    records = []
    seen = set()
    for i in range(320):
        while True:
            names = rng.sample(LAMPS, rng.choice((2, 2, 3, 4)))
            a, b = rng.sample(names, 2)
            other = rng.sample(OTHERS, 2)
            pool = ON if i % 4 == 0 else OFF if i % 4 == 1 else NEGATIVE
            text = rng.choice(pool).format(a=a, b=b, c=other[0])
            if text in seen or text in held_texts:
                continue
            seen.add(text)
            all_names = names + other
            rng.shuffle(all_names)
            state, question, opts = plan_options(text, names, all_names)
            key = (a, i % 4 == 0) if i % 4 < 2 else None
            answers = list(opts.values())
            rng.shuffle(answers)
            records.append({"state": json.dumps(state, ensure_ascii=False), "questions": [{
                "kind": "choice", "question": question, "options": answers, "gold": answers.index(opts[key])}]})
            break
    rng.shuffle(records)
    return records
