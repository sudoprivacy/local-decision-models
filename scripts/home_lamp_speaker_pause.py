"""Contrasts for immediate lamp requests and interruptions, offline use only."""

from home_spoken_pause_probe import _identity


def directed_pairs(held):
    """Vary speaker, urgency and position of the withdrawal within each pair."""
    if held:
        names = ("玄关地脚灯8", "工作台射灯", "角柜氛围灯", "展区灯条3")
        commands = (
            "这事听我安排，马上{v}{}", "这是我本人的要求，现在就{v}{}",
            "先帮忙把{}{s}了嘛", "这就帮我把{}{s}一下呀",
            "按他说的办，现在{v}{}", "我已经想好了，先{v}{}",
        )
        withdrawals = (
            "我收回这句话，{}", "{}，我反悔啦，保持原状",
            "别按这句话做，{}", "{}，我还没考虑好，先放着吧",
        )
    else:
        names = ("储藏间灯", "门厅灯条9", "廊桥灯", "通道顶灯3", "画框灯", "梳妆镜灯4")
        commands = (
            "我说的就是立刻{v}{}", "我本人要你马上{v}{}",
            "是我让你现在把{}{s}了", "照我刚才说的，{v}{}",
            "先把{}给我{s}上吧", "现在替我{s}下{}呗",
            "我采纳这个方案，{v}{}", "我同意了，立刻{v}{}",
            "麻烦现在先{v}{}", "这会儿就给我把{}{s}上",
            "我决定现在{v}{}", "先劳烦你{s}一下{}嘛",
        )
        withdrawals = (
            "取消这个要求，{}", "{}，这事先不办了", "等等，不用{}",
            "{}，算了我撤回", "先别管我说的{}", "{}，先不要执行了",
        )
    for i, name in enumerate(names):
        for verb, short, action in (("打开", "开", "turn_on"), ("关闭", "关", "turn_off")):
            for j, form in enumerate(commands):
                direct = form.format(name, v=verb, s=short)
                pause = withdrawals[(i+j) % len(withdrawals)].format(direct)
                yield name, action, direct, pause


def pairs(held):
    for name, _, direct, pause in directed_pairs(held):
        yield name, direct, pause


def splits(reserved):
    """Reject overlap before taking model scores, including historical evaluations."""
    used = {_identity(text) for text in reserved}
    names = set()
    for held in (False, True):
        result = []
        fixtures = set()
        for name, direct, pause in pairs(held):
            fixtures.add(name)
            for kind, text in (("operate", direct), ("pause", pause)):
                key = _identity(text)
                if not key or key in used or text.count(name) != 1:
                    raise ValueError("Overlapping or ambiguous speaker example")
                used.add(key)
                result.append((kind, text))
        if fixtures & names:
            raise ValueError("Repeated test lamp name")
        names.update(fixtures)
        yield result
