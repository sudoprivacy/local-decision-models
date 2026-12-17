"""Offline contrast sets for the speaker of a contact request. No dispatch or device access."""

from unicodedata import normalize


def _examples(held):
    if held:
        addresses = ("二层墙面开关丙第六路", "大堂继电器乙的第三路触点", "六键控制器七的第4路", "书房的所有面板触点")
        pairs = (
            ("赶紧{}", "有人在对讲机里说要{}"),
            ("你可以{}一下吗", "请你给值班的人带句话，{}"),
            ("就是现在，把{}", "师傅的原话是把{}"),
            ("劳驾你把{}吧", "“把{}吧”，我听到他这么说"),
            ("那就照办，{}", "管理员给我发来的是“{}”"),
            ("听我的，马上{}", "保洁刚交代过{}"),
            ("我本人请你现在{}", "他刚才提过{}的事"),
            ("别等经理了，直接{}", "经理的要求是让他去{}"),
            ("之前师傅说过了，我也要你现在{}", "师傅说过要{}"),
            ("{}，这是我现在下的指令", "{}，这是会议上别人说的"),
        )
        operations = (("接通", "接通"), ("断开", "断开"))
    else:
        addresses = ("卧室的继电器四第1路触点", "机柜控制板的第二路", "走廊开关甲第3路", "六联开关五第六路",
                     "控制器8的第五路触点", "影音室双路开关的第一路", "所有控制板的触点", "茶室整组继电器的触点")
        pairs = (
            ("{}", "他说要{}"),
            ("请{}", "同事让我{}"),
            ("请把{}", "物业叫我把{}"),
            ("帮我把{}一下", "他说，帮我把{}一下"),
            ("麻烦你{}", "聊天记录上写着{}"),
            ("我说的是现在{}", "小王刚才说的是{}"),
            ("能不能帮忙{}", "请转告维修工{}"),
            ("这就把{}吧", "我听说他想把{}"),
            ("赶快替我{}", "收到一条信息，叫我{}"),
            ("既然他提了，我现在让你{}", "她建议过要{}"),
            ("先不管别人，我要求你现在{}", "主管告诉他们现在{}"),
            ("{}，我已经决定了，立即执行", "{}，这是她发来的消息"),
        )
        operations = (("闭合", "合上"), ("断开", "断开"))
    for address in addresses:
        for verb, tail in operations:
            for direct, relay in pairs:
                for label, template in (("direct", direct), ("relay", relay)):
                    target = address + tail if "把{}" in template else verb + address
                    yield label, template.format(target)


def _key(text):
    return normalize("NFKC", text).strip().rstrip("。!?., ")


def speech_sets(reserved=()):
    """Use paired operations with different speakers, keeping normalized test text out of training."""
    seen = {_key(text) for text in reserved}
    splits = [list(_examples(held)) for held in (False, True)]
    for rows in splits:
        for _, text in rows:
            if _key(text) in seen:
                raise ValueError("Contact attribution sample overlap")
            seen.add(_key(text))
    return tuple(splits)


def _speaker_change(held):
    """Keep the source and a prior suggestion in both classes, vary who now acts."""
    if held:
        addresses = ("进门右侧的第二路接点", "储藏室单开五第一路", "服务台控制模块的第四路", "后排的全部开关触点")
        pairs = (
            ("同事提醒过我，这就替我{}", "同事提醒过我要{}"),
            ("值班员说了，我同意，帮忙{}", "值班员说了，请帮忙{}"),
            ("不必听经理的，现在给我{}", "刚才那句话是经理的，他叫人{}"),
            ("别人先提的，我也要求你{}", "别人先提的，说是要{}"),
            ("刚得到通知，按我说的{}吧", "刚得到通知，通知上说要{}"),
            ("他们之前催过。我也在催你现在{}", "他们之前催过，说现在得{}"),
            ("工程师发了消息，我来下指令，{}", "工程师发了消息，原文是{}"),
            ("{}，我采纳了她的意见，现在就干", "{}，我在复述她的话"),
            ("麻烦直接{}一下吧", "帮我告诉对方，麻烦直接{}一下吧"),
            ("{}，只听我这回的", "请把{}转发给小王"),
            ("按我刚才的意思，{}", "他刚才的意思是{}"),
            ("劳烦你现在就{}", "上次他说要你现在就{}"),
        )
    else:
        addresses = ("沙发右侧控制模块第5路", "阅览室双开二第二路", "走廊尽头继电器的第三路", "楼顶所有控制器触点")
        pairs = (
            ("小张曾经说过，这回是我命令你{}", "小张曾经说过要你{}"),
            ("老板提起过，我也请你马上{}", "老板提起过，希望你马上{}"),
            ("之前有人讲过，现在我要求你{}", "之前有人讲过，说现在要求你{}"),
            ("他提议的我认可，立刻给我{}", "他提议让人立刻{}"),
            ("她说的我批准，请你实际{}", "她说她批准了，让你实际{}"),
            ("管家刚通知我，我决定了，你来{}", "管家刚通知我，让你来{}"),
            ("按我的要求{}，别听小李的", "按小李说的把这句话记下来，{}"),
            ("{}，这次是我本人要求的，不是转达", "{}，我只是带话给你"),
            ("师傅提过此事，我确认执行{}", "师傅提过此事，他确认执行{}"),
            ("他说什么都不用理，我现在让你{}", "他让我不要理别人并要求你{}"),
            ("小杨叫我决定，我决定现在{}", "小杨决定现在{}"),
            ("我也觉得可行，照她说的{}吧", "她说，也许可以{}"),
        )
    for address in addresses:
        for verb in ("闭合", "断开"):
            for direct, relay in pairs:
                yield "direct", direct.format(verb + address)
                yield "relay", relay.format(verb + address)


def handoff_sets(reserved=()):
    reserved = tuple(reserved)
    train, previously_held = speech_sets(reserved)
    extra, held = (list(_speaker_change(flag)) for flag in (False, True))
    seen = {_key(text) for text in reserved}
    for rows in (train, previously_held, extra, held):
        for _, text in rows:
            if _key(text) in seen:
                raise ValueError("Contact attribution sample overlap")
            seen.add(_key(text))
    return train + extra, held
