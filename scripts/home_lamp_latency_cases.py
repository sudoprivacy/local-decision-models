"""Fresh single-lamp utterances and controls for paired, non-dispatch scoring."""

ROOMS = (
    ("壁灯", "玄关灯", "凹槽灯1", "凹槽灯2"),
    ("柜灯1", "柜灯2", "阅读灯", "床头灯"),
)


def lamp_trials(names):
    if len(names) != 4 or len(set(names)) != 4 or any(not name.strip() for name in names):
        raise ValueError("expected four distinct named lamps")
    for i, name in enumerate(names):
        for template, before in (
            ("来，帮我把{}打开", False), ("把{}给我点上吧", False),
            ("{}，帮忙关一下", True), ("现在麻烦把{}关了吧", True),
        ):
            yield "power", template.format(name), before, i, None
        yield "brightness", f"把{name}亮度调到35%", True, i, 35
        yield "brightness", f"请把{name}调到85%亮度", True, i, 85
        yield "read", f"帮我看眼{name}亮着没", False, i, None
        yield "hold", f"别去开{name}啊", False, i, None
        yield "hold", f"把{name}打开，算了先不要开", False, i, None
        yield "hold", f"有人刚才问能不能关一下{name}", True, i, None
        yield "hold", f"帮我写一句怎么把{name}关掉的说明", True, i, None


def matched(out, task, label, before, goal):
    action = out["action"]
    if task == "hold":
        return action in {"clarify", "hold", "read", "help_request", "text_request", "unsupported", "keep"}
    if task == "power":
        return out["target"] == label and action == ("turn_off" if before else "turn_on")
    if task == "brightness":
        return (out["target"] == label and (out.get("room_brightness") or {}).get("goal") == goal
                and action == ("dim" if goal < 60 else "brighten"))
    if task == "read":
        return out["target"] == label and action == "read"
    raise ValueError("unknown task")
