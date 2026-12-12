"""Build complete, state-grounded choices for one contact operation."""


def contact_menu(raw, devices):
    options = {}
    labels = set()
    inventory = []
    for row in devices:
        if row["product_type"] not in (7, 13):
            continue
        label = row["label"]
        name = row.get("display_name") or label
        ports = row["state"].get("channel_power")
        if label in labels or not isinstance(ports, dict) or not ports:
            raise ValueError("Incomplete contact inventory")
        labels.add(label)
        description = name if name == label else f"{name}（{label}）"
        states = {}
        for key, before in sorted(ports.items()):
            if not isinstance(key, str) or key not in ("1", "2", "3", "4", "5", "6"):
                raise ValueError("Invalid contact address")
            if row.get("online") is not True or type(before) is not bool:
                states[key] = "不可操作"
                continue
            states[key] = "闭合" if before else "断开"
            goal = not before
            verb = "闭合" if goal else "断开"
            options[label, int(key), goal] = f"{verb}{description}的第{key}路，其他保持原状"
        inventory.append({"设备": description, "各路当前状态": states})
    options.update(
        unchanged="用户要求的状态已经满足，保持现状",
        clarify="设备、路号或方向不明确，所指路不可用，或需要多项操作",
        other="当前没有发出立即切换触点的请求",
    )
    if not inventory or len(options) > 16:
        raise ValueError("Room does not fit contact scoring head")
    return {"员工原话": raw, "现场触点": inventory}, "哪一个选项完整满足员工原话？", options


def menu_decision(key):
    if not isinstance(key, tuple):
        return {"target": "clarify", "action": "clarify"}
    label, channel, goal = key
    return {"target": label, "action": "close_contact" if goal else "open_contact",
            "request_purpose": "operate", "room_contact": {"channel": channel, "goal": goal, "before": not goal}}


def choose_contact_menu(raw, devices, score):
    try:
        state, prompt, options = contact_menu(raw, devices)
    except ValueError:
        return {**menu_decision(None), "inference_ms": 0}
    reversed_options = dict(reversed(list(options.items())))
    votes, cost = score([(state, prompt, options), (state, prompt, reversed_options)], "contact")
    first, second = votes
    return {**menu_decision(first if first == second else None), "inference_ms": cost}
