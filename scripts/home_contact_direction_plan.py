"""Select one complete contact operation from two direction-specific address lists."""

CONTACT_TYPES = (7, 13)
ABSTAIN = "没有要求现在仅对清单中的一个触点做这个动作。"


def address_options(devices, goal):
    direction = "闭合" if goal else "断开"
    options = {}
    for device in devices:
        if device["product_type"] not in CONTACT_TYPES:
            continue
        label = device["label"]
        alias = device.get("display_name") or label
        caption = label if alias == label else f"{label}（{alias}）"
        for number in device["state"].get("channel_power", {}):
            key = label, int(number)
            if key in options:
                raise ValueError("Duplicate contact address")
            options[key] = f"只{direction}{caption}第{number}路触点。"
    options[None] = ABSTAIN
    question = f"员工现在要求单独{direction}哪个触点？查询、暂缓、多步或另一方向请选择没有。"
    return question, options


def select_plan(scorer, text, room, role):
    devices = room["devices"]
    specs = []
    for goal in (True, False):
        question, options = address_options(devices, goal)
        if not 2 <= len(options) <= 16:
            return None, 0
        state = {"员工原话": text}
        specs.extend(((state, question, options), (state, question, dict(reversed(options.items())))))
    choices, elapsed = scorer.option_votes(specs, role)
    close, close_reverse, open_, open_reverse = choices
    if close != close_reverse or open_ != open_reverse or (close is None) == (open_ is None):
        return None, elapsed
    label, number = close if close is not None else open_
    device, = [row for row in devices if row["label"] == label and row["product_type"] in CONTACT_TYPES]
    powers = device["state"]["channel_power"]
    before = powers.get(str(number), powers.get(number))
    if device["online"] is not True or type(before) is not bool:
        return None, elapsed
    goal = close is not None
    action = "keep" if before == goal else ("close_contact" if goal else "open_contact")
    plan = {"target": label, "action": action, "channel": number}
    if before != goal:
        plan["room_contact"] = {"channel": number, "before": before, "goal": goal}
    return plan, elapsed
