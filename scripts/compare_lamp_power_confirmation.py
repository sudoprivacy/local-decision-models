"""Offline, synthetic test of the last power-on question only (R494).

Run compare(scorer.kelvin_votes) with the isolated room scorer. A positive
means power on the selected lamp now. A negative can request another action
or another lamp. These results measure neither a complete plan nor execution.
"""
from statistics import median

from home_room_brightness import confirm_power_on

LAMPS = (
    "廊灯",
    "镜前灯",
    "洗手台灯3",
    "门口灯条2",
)

ALLOW = (
    "麻烦你只把{}开起来吧",
    "别的灯我没让你动，{}给我打开就行",
    "除了{}要点亮之外其余保持现在这样",
    "{}麻烦现在打开，其它就不管了",
    "其余的照旧，给我开一下{}",
    "{}亮起来，别顺便开旁边的",
    "帮忙点一下{}，就这一个",
    "我要的是只开{}啊",
    "单独点亮{}可以吗",
    "屋子暗，开一下{}",
    "就打开{}吧，别调它的亮度",
    "开{}，不要碰别的开关",
    "先把{}打开，其他我自己弄",
    "{}开了就成",
    "让{}亮一下，其他保持",
    "{}帮我亮起来呗",
)

DENY = (
    "我没说要把{}开起来",
    "{}别亮起来，别的照旧",
    "请保留{}现在的开关状态",
    "我不需要你只开{}",
    "暂时先别把{}点亮",
    "之前说的开{}先不做了",
    "开一下{}，等一下，现在先不要",
    "明早再亮{}",
    "他刚说只开{}就行",
    "她在电话里让我把{}打开",
    "把开{}这句话记下来",
    "给我写一段只打开{}的操作步骤",
    "说一下要怎么开{}",
    "解释一下如何只点亮{}",
    "如果我让你打开{}会发生什么",
    "{}在开着吗",
    "看一下{}有没有点亮",
    "只帮我把{}的亮度加一点",
    "调高{}，其他不动",
    "{}变亮一点就行了",
    "光调{}到百分之四十就行，不用开",
    "把{}的色温改到4000K",
    "{}不要通电，只设亮度",
    "保持{}，其他灯打开",
    "除了{}，别的都点亮",
    "{}继续关着，只打开走道另一盏",
    "开其他灯就行，{}留着别开",
    "待会我来开{}，你不用管",
    "把{}开关的位置告诉我",
    "把{}这个灯关了就可以",
    "我在打比方，比如只开{}",
    "打开{}这个操作是他提议的",
)


def baseline(text):
    """Take both questions from the real confirmation routine without scoring."""
    captured = []

    def record(first, second):
        captured.extend((first, second))
        return ("other", "other"), 0

    confirm_power_on({"inference_ms": 0}, text, None, record)
    first, second = captured
    return first, second


def variant(mode, name, prompts):
    if mode == 0:
        return prompts
    (state, _, choices), _ = prompts
    state = {**state, "选中灯具": name}
    if mode == 2:
        question = "只看选中灯具，员工本人现在要打开它吗？其他灯保持原样与打开选中灯具可以同时成立。"
    elif mode == 4:
        question = f"要求现在点亮「{name}」吗？"
        choices = {
            "power": "现在开这盏灯，包括只开它而不动别的灯",
            "other": "本轮没有要求现在开它，或只是调光、转述、计划、询问、撤销、说明",
        }
    else:
        raise ValueError("unknown confirmation variant")
    return (state, question, choices), (state, question, dict(reversed(list(choices.items()))))


def cases():
    """Rotate which variant runs first. Never pass labels or mode to the scorer."""
    modes = (0, 2, 4)
    for index, template in enumerate(ALLOW + DENY):
        for i, name in enumerate(LAMPS):
            prompts = baseline(template.format(name))
            for k in range(len(modes)):
                mode = modes[(index + i + k) % len(modes)]
                yield mode, index < len(ALLOW), variant(mode, name, prompts)


def compare(choose_pair):
    reports = {}
    times = {}
    for mode, wanted, prompts in cases():
        votes, ms = choose_pair(*prompts)
        forward, backward = votes
        if forward not in ("power", "other") or backward not in ("power", "other"):
            raise ValueError("invalid confirmation vote")
        selected = forward == backward == "power"
        row = reports.setdefault(mode, dict(positive=0, negative=0, hits=0, false_accepts=0, split=0))
        row["positive" if wanted else "negative"] += 1
        row["hits" if wanted else "false_accepts"] += int(selected)
        row["split"] += int(forward != backward)
        times.setdefault(mode, []).append(ms)
    return {key: {**row, "median_ms": median(times[key])} for key, row in reports.items()}
