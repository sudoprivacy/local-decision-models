"""Cross-check a proposed lamp set by asking for a fresh selection from the room inventory."""


def catalog_question(text, snapshot, proposed, *, reverse=False):
    from home_room_selection import room_power_groups

    rows = snapshot["devices"]
    if reverse:
        rows = list(reversed(rows))
    lamps = {row["label"]: row.get("display_name", row["label"]) for row in rows if row["product_type"] == 3}
    labels = tuple(sorted(proposed))
    if (len(lamps) != sum(row["product_type"] == 3 for row in rows)
            or len(set(lamps.values())) != len(lamps) or len(labels) < 2
            or len(labels) != len(set(labels)) or not set(labels) <= lamps.keys()):
        raise ValueError("Scope review requires a unique lamp inventory and registered members")
    groups = {}
    for name, members in room_power_groups({"devices": rows}).items():
        ids = tuple(sorted(row["label"] for row in members))
        if all(label in lamps for label in ids):
            groups.setdefault(ids, name)
    groups.setdefault(labels, "指定的这些灯")
    if len(groups) + 1 > 16:
        return None
    choices = {}
    for ids, name in groups.items():
        description = name.replace("灯具保留：", "保留不动的灯具类别为")
        listed = "、".join(lamps[label] for label in ids)
        choices[ids] = f"{description}。本次操作{len(ids)}盏：{listed}。"
    choices["other"] = "另一个范围、没有即时灯光操作，或无法确定。"
    if reverse:
        choices = dict(reversed(choices.items()))
    state = {"员工原话": text, "房间登记的全部灯具": list(lamps.values()), "登记总数": len(lamps)}
    return state, "按照原话，应该现在同时操作哪一份完整灯具清单？", choices


def review_lamp_scope(text, room, labels, choose, batch=None):
    first = catalog_question(text, room, labels)
    if first is None:
        return None, 0
    required = tuple(sorted(labels))
    if batch is None:
        selected, cost = choose(*first)
        return selected == required, cost
    second = catalog_question(text, room, labels, reverse=True)
    votes, cost = batch((first, second))
    forward, backward = votes
    return forward == backward == required, cost
