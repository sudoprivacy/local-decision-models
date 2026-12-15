"""Build complete, bounded power-plan alternatives from a registered lamp inventory."""

from home_room_selection import room_power_groups


def complete_plan_question(text, snapshot):
    lamps = [row for row in snapshot["devices"] if row["product_type"] == 3]
    labels = [row["label"] for row in lamps]
    names = [row.get("display_name") or row["label"] for row in lamps]
    if len(lamps) < 2 or len(set(labels)) != len(labels) or len(set(names)) != len(names):
        return None

    registered = {}
    for title, members in room_power_groups({"devices": lamps}).items():
        if len(members) < 2:
            continue
        ids = tuple(sorted(row["label"] for row in members))
        registered.setdefault(ids, title)

    # Two actions per subset plus the option to decline must fit the trained head.
    if not registered or 2 * len(registered) + 1 > 16:
        return None
    display = dict(zip(labels, names, strict=True))
    state = {"员工原话": text, "房间灯具": names}
    plans = {None: "原话不要求立即执行这里任何一项完整开关方案；包括保持、禁止、询问、稍后或多种不同动作。"}
    for ids, title in registered.items():
        included = "、".join(display[label] for label in ids)
        rest = "、".join(display[label] for label in sorted(set(labels).difference(ids)))
        scope_text = f"{title}（{included}）"
        remainder = f"，其余灯（{rest}）保持原样" if rest else ""
        for action, verb in (("turn_on", "打开"), ("turn_off", "关闭")):
            plans[(ids, action)] = f"现在{verb}{scope_text}{remainder}。"

    return state, "阅读员工整句话，从登记的可执行方案中选出符合其全部要求的一项。", plans
