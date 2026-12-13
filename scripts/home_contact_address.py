"""Score a single contact address and direction directly from the employee's words."""

def score_contact_address(scorer, text, room):
    devices = {}
    addresses = {}
    powers = {}
    for row in room["devices"]:
        if row["product_type"] not in (7, 13):
            continue
        label = row["label"]
        name = row.get("display_name", label)
        caption = label if name == label else f"{label}（{name}）"
        devices[label] = caption
        for number, before in (row["state"].get("channel_power") or {}).items():
            address = (label, int(number))
            addresses[address] = f"{caption}的第 {number} 路触点"
            powers[address] = before if row["online"] is True else None
    if not addresses or len(addresses) + 1 > 16 or len(devices) + 1 > 16:
        return None, 0
    context = {"员工原话": text}
    address_options = {**addresses, None: "其他、涉及多路、未点名或不是已登记的触点"}
    device_options = {**devices, None: "其他、无法确定或提到多个设备"}
    numbers = {i: f"仅第 {i} 路" for i in range(1, 7)}
    numbers[None] = "没有单独指定这六路中的一个通道，或涉及多路"
    operation = {"close": "立即使一个指定的输出触点闭合、通电",
                 "open": "立即使一个指定的输出触点断开、断电",
                 None: "其他意图，例如查询、说明、暂缓、设置规则或还要求其他操作"}
    questions = [
        (context, "原话要求切换哪一个具体输出？选完整设备名和路号。", address_options),
        (context, "点名的设备是哪一台？设备的编号不是输出的路号。", device_options),
        (context, "除设备名字外，句子中要切换第几路输出？", numbers),
        (context, "整句是否明确要求现在切换一个触点？方向是什么？", operation),
    ]
    reverse = [(state, prompt, dict(reversed(options.items()))) for state, prompt, options in questions]
    votes, elapsed = scorer.option_votes(questions + reverse, "default")
    votes = list(votes)
    if len(votes) != 8:
        raise ValueError("Incomplete contact address scores")
    address, label, number, goal = votes[:4]
    if votes[:4] != votes[4:] or address not in addresses or address != (label, number) or goal is None:
        return None, elapsed
    before = powers[address]
    if type(before) is not bool:
        return None, elapsed
    closed = goal == "close"
    action = "keep" if before == closed else ("close_contact" if closed else "open_contact")
    plan = {"target": label, "action": action, "channel": number}
    if before != closed:
        plan["room_contact"] = {"channel": number, "before": before, "goal": closed}
    return plan, elapsed
