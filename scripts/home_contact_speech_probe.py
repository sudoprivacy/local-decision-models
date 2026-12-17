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


def speech_sets(reserved=()):
    """Use paired operations with different speakers, keeping normalized test text out of training."""
    def key(text):
        return normalize("NFKC", text).strip().rstrip("。!?., ")

    seen = {key(text) for text in reserved}
    splits = [list(_examples(held)) for held in (False, True)]
    for rows in splits:
        for _, text in rows:
            if key(text) in seen:
                raise ValueError("Contact attribution sample overlap")
            seen.add(key(text))
    return tuple(splits)
