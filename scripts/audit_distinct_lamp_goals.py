"""Unseen combinations for an offline room replay, independent of the user's actual inventory."""


def lamp_goal_cases(names):
    if len(names) != 4 or len(set(names)) != len(names):
        raise ValueError("Expected four distinct lamp names")
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        # Test both higher and lower starting values, and a relative adjustment.
        for text, before, target, amount, literal in (
            (f"帮忙把{name}亮度定在55%，辛苦啦", 25, 55, 55, "55%"),
            (f"{name}给我留四成亮就可以了", 85, 40, 40, "四成"),
            (f"给{name}的亮度再加15个百分点", 35, 50, 15, "15个百分点"),
            (f"请让{name}的亮度降到35%", 75, 35, 35, "35%"),
        ):
            yield "brightness", text, name, before, target, amount, literal
        yield "kelvin", f"请把{name}的色温调至4000K，谢谢", name, 3000, 4000, None, None
        yield "kelvin", f"{name}这边色温改成4000K吧", name, 5500, 4000, None, None
        for category, raw in (
            ("mixed", f"麻烦{name}调到55%亮，另外{other}要熄掉"),
            ("mixed", f"{other}打开的同时，把{name}亮度也设在55%"),
            ("mixed", f"窗帘拉到一半，再把{name}改成55%亮度"),
            ("deny", f"不用把{name}改成55%了"),
            ("later", f"下午茶开始时把{name}调成55%，先别改"),
            ("explain", f"教我怎样把{name}亮度设成55%，不用你动"),
        ):
            yield category, raw, name, 35, None, 55, "55%"


def check_answer(case, answer, labels):
    kind, _, name, before, target, _, _ = case
    if answer["executed"] is not False:
        raise ValueError("Only non-dispatch scoring is allowed")
    if target is None:
        return None
    if kind == "brightness":
        key, other = "room_brightness", "room_kelvin"
        action = "brighten" if target > before else "dim"
    elif kind == "kelvin":
        key, other = "room_kelvin", "room_brightness"
        action = "cooler" if target > before else "warmer"
    else:
        raise ValueError("Unknown lamp property")
    detail = answer.get(key) or {}
    return (answer.get("target") == labels[name] and answer["action"] == action
            and detail.get("before") == before and detail.get("goal") == target
            and not set(answer).intersection({other, "members", "steps", "room_contact",
                                              "same_lamp_open", "room_power_confirmation"}))
