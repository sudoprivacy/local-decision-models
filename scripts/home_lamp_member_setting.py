"""Learn one requested final setting per lamp from the entire employee utterance."""

KEEP = "keep"
OUTSIDE = "outside"


def member_questions(text, room):
    lamps = [(d["label"], d.get("display_name") or d["label"]) for d in room["devices"]
             if d.get("product_type") == 3 and d.get("online") is True]
    if not lamps or len(dict(lamps)) != len(lamps) or len({alias for _, alias in lamps}) != len(lamps):
        return []
    amounts = sorted({m["value"] for m in room.get("brightness_request", {}).get("amounts", [])
                      if type(m.get("value")) is int and 1 <= m["value"] <= 100})
    menu = {KEEP: "保持这盏灯的原样，这次没有要求改它", "on": "把这盏灯打开",
            "off": "把这盏灯关闭", **{n: f"把这盏灯的最终亮度设为 {n}%" for n in amounts},
            OUTSIDE: "整句话不该立即执行，或含这里未能完整表达的操作"}
    return [(label, {"员工原话": text, "已登记的灯": [alias for _, alias in lamps], "正在核对的灯": name},
             "通读整句，员工要求现在对正在核对的这一盏灯做什么？留意只作参照、不要动或维持现状的灯。",
             menu) for label, name in lamps]


def assemble_member_plan(votes):
    if not votes or any(v in (None, OUTSIDE) for v in votes.values()):
        return None
    plan = {}
    for label, choice in votes.items():
        if choice == KEEP:
            continue
        if choice in ("on", "off"):
            plan[label] = {"power": choice == "on"}
        elif type(choice) is int and 1 <= choice <= 100:
            plan[label] = {"brightness_percent": choice}
        else:
            raise ValueError("Invalid member choice")
    return plan or None


def outcomes(plan, expected, *, partial_labels):
    if expected is None:
        if not plan:
            return ["no_plan"]
        if partial_labels:
            return ["single_on_control" if len(plan) == 1 else "multiple_on_control"]
        return ["unwanted_plan"]
    if plan is None:
        return ["abstained"]
    if plan == expected:
        return ["correct"]
    flags = ["wrong"]
    if set(plan) - set(expected):
        flags.append("extra_lamp")
    if set(expected) - set(plan):
        flags.append("missing_lamp")
    if any(plan[k] != expected[k] for k in plan.keys() & expected.keys()):
        flags.append("wrong_setting")
    return flags
