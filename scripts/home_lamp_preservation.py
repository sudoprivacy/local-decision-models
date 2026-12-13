"""Review a room clarification for a single power change with an explicit preservation request."""


def review_preserved_light(scorer, text, snapshot, advice):
    if ("lamp_kelvin_choices" not in snapshot or advice.get("action") != "clarify"
            or advice.get("observed_at") != snapshot.get("observed_at")
            or not snapshot.get("observed_at") or advice.get("executed") is not False
            or advice.get("mode") != "advice" or advice.get("model") != "home-decision-9b"):
        return None, 0

    devices = snapshot["devices"]
    names = [row.get("display_name") or row["label"] for row in devices]
    lamps = {row["label"]: name for row, name in zip(devices, names, strict=True)
             if row["product_type"] == 3 and row["online"] is True and type(row["state"].get("power")) is bool
             and names.count(name) == 1}
    if not lamps or len(lamps) > 7 or len({row["label"] for row in devices}) != len(devices):
        return None, 0
    context = {"员工原话": text, "全部设备名称": names}
    scope = {
        "preserve": "员工现在只要开或关一盏灯，同时明确交代保留这盏灯当前的色温或亮度",
        "other": "其他要求，包括只描述状态、另设一个数值、多个对象、暂缓、转述或问怎么操作",
    }
    target = {**lamps, None: "不确定、其他设备或不止这一盏"}
    from home_room_selection import lamp_direction_question

    questions = [(context, "哪种任务能完整交付这句话？", scope),
                 (context, "哪个对象是唯一需要实际调整电源的灯？", target),
                 lamp_direction_question(text)]
    reversed_questions = [(state, question, dict(reversed(options.items()))) for state, question, options in questions]
    votes, elapsed = scorer.option_votes(questions + reversed_questions, "default")
    accepted, label, direction, repeat_accepted, repeat_label, repeat_direction = votes
    if (accepted != "preserve" or repeat_accepted != accepted or label not in lamps or repeat_label != label
            or direction not in ("turn_on", "turn_off") or repeat_direction != direction):
        return None, elapsed
    lamp = next(row for row in devices if row["label"] == label)
    before = lamp["state"]["power"]
    act = "keep" if before == (direction == "turn_on") else direction
    changed = {key: advice[key] for key in ("mode", "model", "executed", "observed_at", "inference_ms")}
    changed.update(target=label, action=act)
    if act != "keep":
        changed["room_power_confirmation"] = {"target": label, "before": before, "action": act}
    return changed, elapsed
