"""Score the requested family, every-channel scope, and contact direction in one decision."""

OPTIONS = {
    "panel_close": "立即闭合全部墙面开关面板的全部触点，只操作这些触点",
    "panel_open": "立即断开全部墙面开关面板的全部触点，只操作这些触点",
    "relay_close": "立即闭合全部继电器或双路控制器的全部触点，只操作这些触点",
    "relay_open": "立即断开全部继电器或双路控制器的全部触点，只操作这些触点",
    "partial": "只针对一部分触点或设备，有排除项，或各通道的动作不同",
    "compound": "要求同时处理不同设备类别或多个不同操作",
    "unspecified": "没有明确是哪一类物理设备，泛指触点、输出或电源",
    "other": "其他意图或设备属性，包括查询、教学、否定、将来、灯光、窗帘和设备自身的背光",
}


def known_contacts(row):
    channels = row.get("state", {}).get("channel_power")
    return (row.get("online") is True and isinstance(channels, dict) and bool(channels)
            and all(type(value) is bool for value in channels.values()))


def contact_plan_question(text, snapshot):
    inventory = {}
    for kind, key in ((13, "墙面开关面板"), (7, "双路继电器")):
        members = []
        for row in snapshot["devices"]:
            if row["product_type"] != kind:
                continue
            channels = sorted(row["state"]["channel_power"]) if known_contacts(row) else None
            members.append({"设备": row.get("display_name", row["label"]), "路号": channels})
        if members:
            inventory[key] = members
    if not inventory:
        return None
    return ({"员工原话": text, "登记的触点设备": inventory},
            "完整执行这句话，需要现在对哪些实体的哪些路做什么？只有整句话都匹配时才选整组通断。", OPTIONS)



def contact_plan_result(choice, snapshot):
    """Translate the selected whole group into its registered members for review."""
    groups = {"panel_close": (13, "全部开关面板", "close_contact"),
              "panel_open": (13, "全部开关面板", "open_contact"),
              "relay_close": (7, "全部双路继电器", "close_contact"),
              "relay_open": (7, "全部双路继电器", "open_contact")}
    if choice not in OPTIONS:
        raise ValueError("Unknown contact plan choice")
    if choice not in groups:
        return None
    kind, group, action = groups[choice]
    rows = [row for row in snapshot["devices"] if row["product_type"] == kind]
    if not all(known_contacts(row) for row in rows):
        return None
    members = [row["label"] for row in rows]
    if not members or len(members) != len(set(members)):
        return None
    return {"target": "group", "action": action, "group": group, "members": members}


def review_contact_plan(text, snapshot, score, fallback):
    spec = contact_plan_question(text, snapshot)
    if spec is None:
        return fallback(text, snapshot)
    state, question, options = spec
    reversed_options = dict(reversed(list(options.items())))
    votes, elapsed = score([spec, (state, question, reversed_options)], "contact")
    first, second = votes
    if first == second:
        selected = contact_plan_result(first, snapshot)
        if selected is not None:
            return {**selected, "inference_ms": elapsed}
    decision = fallback(text, snapshot)
    elapsed += decision["inference_ms"]
    if decision["target"] == "group" and decision["action"] in ("open_contact", "close_contact"):
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
    return {**decision, "inference_ms": elapsed}
