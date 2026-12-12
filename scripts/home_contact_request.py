"""Construct independent address and direction questions for a complete contact request."""


def contact_request_questions(text, devices):
    """Use registered outputs as choices. The employee's wording is preserved in both rows."""
    inventory = []
    addresses = {}
    for device in devices:
        if device["product_type"] not in (7, 13):
            continue
        label = device["label"]
        name = device.get("display_name", label)
        channels = sorted(device["state"].get("channel_power", {}))
        if not channels:
            continue
        description = label if name == label else f"{label}（{name}）"
        inventory.append({"设备": label, "名称": name, "输出路号": channels})
        for channel in channels:
            key = (label, int(channel))
            if key in addresses:
                raise ValueError("duplicate contact address")
            addresses[key] = f"只切换{description}的第{channel}路触点"
    addresses.update(
        clarify="设备、路号或方向不明确，或所指触点不在清单，需要询问",
        multiple="本次要求执行多个动作，单个触点动作不能完成整句要求",
        other="当前没有要求切换触点，例如查询、禁止、以后再做，或只操作其他设备",
    )
    # The deployed checkpoint's JEV head has 16 choice slots.
    if len(addresses) > 16:
        raise ValueError("contact addresses exceed this checkpoint's 16 choice slots")
    state = {"员工原话": text, "登记触点": inventory}
    return (
        (state, "哪个选项完整表达员工现在要操作的对象？设备别名和路号都要对应。", addresses),
        (
            state,
            "员工现在明确要求只切换一个指定触点时，要将它设为什么状态？",
            {
                True: "闭合、接通或合闸，让指定的一路导通",
                False: "断开、切断或分闸，让指定的一路不导通",
                "undecided": "不能确定一条完整的即时切换指令",
            },
        ),
    )


def contact_decision(address, direction):
    if isinstance(address, str):
        return address
    if type(direction) is not bool:
        return "clarify"
    return (*address, direction)


def factor_questions(text, devices):
    contacts = [d for d in devices if d["product_type"] in (7, 13)]
    inventory = {
        d["label"]: (d.get("display_name", d["label"]), sorted(map(int, d["state"]["channel_power"])))
        for d in contacts
    }
    if len(inventory) != len(contacts) or not 1 <= len(contacts) <= 13:
        raise ValueError("expected a finite set of unique registered contact devices")
    state = {"员工原话": text, "设备编号、别名和已安装路号": inventory}
    targets = {label: f"{name}（{label}）" for label, (name, _) in inventory.items()}
    targets[None] = "未明确指定一台登记设备"
    channels = {n: f"该设备的第 {n} 路输出" for n in sorted({n for _, ports in inventory.values() for n in ports})}
    channels[None] = "没有唯一指定要动的输出路号"
    directions = {True: "闭合触点，接通这一输出", False: "断开触点，切断这一输出", None: "没有提出明确的即时切换方向"}
    scope = {
        "single": "现在只执行一个明确触点动作，其余设备可以保持不变",
        "multiple": "同时要求改变其他路或其他设备，只动一路会漏掉指令",
        "clarify": "要动哪台、哪一路或往哪个方向还需要确认",
        "other": "当前无需切换触点，包括查询、禁止操作、教程和未来的计划",
    }
    return [
        (state, "原话中要求改变的那台设备是哪台？别名和编号指同一台。", targets),
        (state, "员工要求改变该设备的哪个输出？注意区分要改的路和要求保持原样的路。", channels),
        (state, "员工对该路输出明确要求的目标通断状态是什么？", directions),
        (state, "哪种处理方式完整满足这句原话？", scope),
    ]


def score_contact_request(text, devices, batch, *, address_review=None):
    """Resolve one complete request. A disagreement costs no further model calls."""
    contacts = [row for row in devices if row["product_type"] in (7, 13)]
    ports = [row["state"].get("channel_power") for row in contacts]
    decision = {"target": "clarify", "action": "clarify", "inference_ms": 0}
    # Unknown ports still belong to the room. Silently omitting them could
    # turn an ambiguous request into a single apparent match.
    if not contacts or not all(ports) or sum(map(len, ports)) + 3 > 16:
        return decision

    def in_both_orders(questions, score):
        ordered = list(questions)
        reverse = [(state, question, dict(reversed(list(options.items()))))
                   for state, question, options in ordered]
        answers, cost = score(ordered + reverse)
        decision["inference_ms"] += cost
        answers = list(answers)
        if len(answers) != len(ordered) * 2:
            raise ValueError("Incomplete contact scores")
        return answers[:len(ordered)], answers[len(ordered):]

    if address_review is not None:
        first, second = in_both_orders(factor_questions(text, contacts), batch)
        if first != second or first[3] != "single":
            return decision
        label, channel, goal = first[:3]
    else:
        first, second = in_both_orders(contact_request_questions(text, contacts), batch)
        address, goal = first
        if first != second or not isinstance(address, tuple):
            return decision
        label, channel = address
    row = next((r for r in contacts if r["label"] == label), None)
    if row is None or type(goal) is not bool or type(channel) is not int:
        return decision
    before = row["state"]["channel_power"].get(str(channel))
    if row["online"] is not True or type(before) is not bool:
        return decision
    if address_review is not None:
        # The specialist can agree with itself on the wrong output. Ask the operational
        # adapter to identify the whole address and direction from the original request.
        first, second = in_both_orders(contact_request_questions(text, contacts), address_review)
        if first != second or first != [(label, channel), goal]:
            return decision
    if address_review is None:
        first, second = in_both_orders(factor_questions(text, contacts), batch)
        scopes = (first[3], second[3])
        if (first[:3] != [label, channel, goal] or second[:3] != first[:3]
                or "single" not in scopes or any(scope not in ("single", "clarify") for scope in scopes)):
            return decision
    decision.update(target=label, request_purpose="operate")
    if before == goal:
        decision.update(action="keep", panel_part="channel", channel=channel)
    else:
        decision.update(action="close_contact" if goal else "open_contact",
                        room_contact={"channel": channel, "before": before, "goal": goal})
    return decision
