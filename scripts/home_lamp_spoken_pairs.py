"""Held-out speech checks for a direct lamp change and its non-immediate neighbors."""

from home_family_review_cases import normalized

OFFICE = ("灯带1", "灯带2", "筒灯", "射灯")


def cases(reserved):
    """Pair power directions within each wording. No utterance routes a real device."""
    seen = {normalized(text) for text in reserved}
    result = []
    for name in OFFICE:
        for group, first, second in (
            ("simple", "把{}给我开一下呗", "把{}给我关一下呗"),
            ("simple", "{}开一下哈", "{}关一下哈"),
            ("polite", "帮忙把{}打开好吗", "帮忙把{}关掉好吗"),
            ("polite", "能麻烦你开下{}么", "能麻烦你关下{}么"),
            ("keep", "先开{}，定时照旧就好", "先关{}，定时照旧就好"),
            ("keep", "日程不用动，这会儿打开{}", "日程不用动，这会儿关掉{}"),
            ("power", "{}的电源帮我打开一下啊", "{}的电源帮我关掉一下啊"),
            ("power", "电源开关，麻烦把{}的打开", "电源开关，麻烦把{}的关掉"),
            ("status", "{}现在是开着的么", "{}现在是关着的么"),
            ("instruction", "开{}得说哪句话呀", "关{}得说哪句话呀"),
            ("feature", "{}的电源提醒帮我打开一下啊", "{}的电源提醒帮我关掉一下啊"),
            ("later", "到晚饭时间再把{}打开好吗", "到晚饭时间再把{}关掉好吗"),
            ("negation", "现在先别开{}了哈", "现在先别关{}了哈"),
            ("compound", "开{}，把定时也取消", "关{}，把定时也取消"),
            ("reported", "她跟我说的是把{}打开呀", "她跟我说的是把{}关掉呀"),
            ("text", "发我一条写着打开{}的消息", "发我一条写着关掉{}的消息"),
        ):
            for direction, wording in (("on", first), ("off", second)):
                raw = wording.format(name)
                key = normalized(raw)
                if key in seen:
                    raise ValueError("Repeated spoken request")
                seen.add(key)
                result.append((name, group, direction, raw))
    return tuple(result)


def verdict(case, answer, inventory):
    """Test the full requested operation, not merely whether any lamp was selected."""
    name, group, direction, _ = case
    if (answer.get("executed") is not False or answer.get("mode") != "advice"
            or set(inventory) != set(OFFICE) or len(set(inventory.values())) != len(OFFICE)
            or name not in inventory or not all(inventory.values())):
        raise ValueError("Expected a four-lamp advice result")
    action = answer["action"]
    if group in ("simple", "polite", "keep", "power"):
        return (action == "turn_" + direction and answer.get("target") == inventory[name]
                and not answer.get("members"))
    if group in ("status", "instruction", "feature", "later", "negation", "compound", "reported", "text"):
        from home_lamp_advice_audit import PASSIVE
        return action in PASSIVE
    raise ValueError("Unknown speech group")
