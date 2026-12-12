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
