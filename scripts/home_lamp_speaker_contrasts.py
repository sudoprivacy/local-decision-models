"""Synthetic lamp requests that differ in who is asking for an action now."""

from home_family_review_cases import normalized

FIT_LAMPS = ("餐边吊灯", "书房壁灯", "玄关顶灯", "茶台灯带", "东厅射灯", "庭院路径灯")
HELD_LAMPS = ("洗手台镜前灯", "客卧筒灯", "楼梯地脚灯", "橱窗灯带")


def _phrases(held):
    # The same suggestion can be accepted by the current speaker, reported, or withdrawn.
    if held:
        yield ("朋友的主意不错，我同意了，这就替我{}",
               "朋友的主意是这就替我{}",
               "朋友的主意不错，我同意了，这就替我{}，哦不先维持现状")
        yield ("楼下那位说得在理，按我现在的要求{}吧",
               "楼下那位的原话是，按我现在的要求{}吧",
               "楼下那位说得在理，按我现在的要求{}吧，先打住")
        yield ("组里有人提过这事，我也想这么办，现在劳烦你{}",
               "组里有人发来一句，我也想这么办，现在劳烦你{}",
               "组里有人提过这事，我也想这么办，现在劳烦你{}，等等我改主意了")
        yield ("是别人先提的，不过现在是我请你{}",
               "我只是在转述，是别人先提的，不过现在是我请你{}",
               "是别人先提的，不过现在是我请你{}，撤回这条要求")
    else:
        yield ("家人提议过，我接受这个方案，请立即{}",
               "家人的提议是请立即{}",
               "家人提议过，我接受这个方案，请立即{}，算了别动了")
        yield ("上次师傅说得对，我决定照做，帮忙{}",
               "上次师傅说帮忙{}",
               "上次师傅说得对，我决定照做，帮忙{}，等等不用了")
        yield ("刚听完大家的意见，我拍板了，现在就给我{}",
               "群聊里写着我拍板了，现在就给我{}",
               "刚听完大家的意见，我拍板了，现在就给我{}，先别执行")
        yield ("她的建议我采纳了，你这会儿就{}吧",
               "她说你这会儿就{}吧",
               "她的建议我采纳了，你这会儿就{}吧，算了我收回")
        yield ("刚才他提过，现在我明确要你{}",
               "我复述一下他的话，现在我明确要你{}",
               "刚才他提过，现在我明确要你{}，不对先保持原样")
        yield ("别人推荐的办法我同意，麻烦现在{}",
               "别人给我留了条消息，麻烦现在{}",
               "别人推荐的办法我同意，麻烦现在{}，取消刚刚的操作要求")


def cases(reserved=()):
    """Keep the three variants together and reject overlap with earlier experiments."""
    taken = {normalized(text) for text in reserved}
    result = []
    for held, lamps in ((False, FIT_LAMPS), (True, HELD_LAMPS)):
        rows = []
        for lamp in lamps:
            for verb, action in (("打开", "turn_on"), ("关闭", "turn_off")):
                for group in _phrases(held):
                    for role, phrase in zip(("adopt", "report", "withdraw"), group, strict=True):
                        raw = phrase.format(verb + lamp)
                        key = normalized(raw)
                        if key in taken:
                            raise ValueError("Overlapping speaker request")
                        taken.add(key)
                        rows.append((role, lamp, action, raw))
        result.append(tuple(rows))
    return tuple(result)


def direct_examples(reserved):
    """Balance the two non-operative variants with another independent direct request."""
    taken = {normalized(text) for text in reserved}
    rows = []
    for lamp in FIT_LAMPS:
        for verb, action in (("打开", "turn_on"), ("关闭", "turn_off")):
            for template in (
                "同事提过这回事，我也赞成，麻烦你这就{}吧",
                "他们的意见已经听过了，我想让你现在{}",
                "有人提议要调灯，我做主，请帮我{}",
                "按她说的办，你现在替我{}就好",
                "我刚和家里人商量好了，请你{}",
                "前面说的方案我接受了，直接给我{}吧",
            ):
                raw = template.format(verb + lamp)
                if normalized(raw) in taken:
                    raise ValueError("Overlapping direct request")
                taken.add(normalized(raw))
                rows.append(("direct", lamp, action, raw))
    return tuple(rows)
