"""Build complete, bounded power-plan alternatives from a registered lamp inventory."""

from home_room_selection import room_power_groups


def complete_plan_question(text, snapshot):
    lamps = [row for row in snapshot["devices"] if row["product_type"] == 3]
    labels = [row["label"] for row in lamps]
    names = [row.get("display_name") or row["label"] for row in lamps]
    if len(lamps) < 2 or len(set(labels)) != len(labels) or len(set(names)) != len(names):
        return None

    registered = {}
    for title, members in room_power_groups({"devices": lamps}).items():
        if len(members) < 2:
            continue
        ids = tuple(sorted(row["label"] for row in members))
        registered.setdefault(ids, title)

    # Two actions per subset plus the option to decline must fit the trained head.
    if not registered or 2 * len(registered) + 1 > 16:
        return None
    display = dict(zip(labels, names, strict=True))
    state = {"员工原话": text, "房间灯具": names}
    plans = {None: "原话不要求立即执行这里任何一项完整开关方案；包括保持、禁止、询问、稍后或多种不同动作。"}
    for ids, title in registered.items():
        included = "、".join(display[label] for label in ids)
        rest = "、".join(display[label] for label in sorted(set(labels).difference(ids)))
        scope_text = f"{title}（{included}）"
        remainder = f"，其余灯（{rest}）保持原样" if rest else ""
        for action, verb in (("turn_on", "打开"), ("turn_off", "关闭")):
            plans[(ids, action)] = f"现在{verb}{scope_text}{remainder}。"

    return state, "阅读员工整句话，从登记的可执行方案中选出符合其全部要求的一项。", plans


def selected_group_effect_question(text, snapshot, plan):
    """Recheck direction after the scorer has already identified a proper subset of lamps."""
    if plan.get("target") != "group" or plan.get("action") not in {"turn_on", "turn_off"}:
        return None
    selected = plan.get("members")
    lamps = [row for row in snapshot["devices"] if row["product_type"] == 3]
    labels = {row["label"] for row in lamps}
    if (not isinstance(selected, list) or len(selected) < 2 or len(set(selected)) != len(selected)
            or not set(selected) < labels):
        return None
    inside, outside = [], []
    for row in lamps:
        group = inside if row["label"] in selected else outside
        group.append(row.get("display_name") or row["label"])
    state = {"员工完整原话": text, "待核对的整组灯": inside, "其他灯": outside}
    options = {
        "turn_on": "现在把清单内每盏灯打开，清单外全部保持原状。",
        "turn_off": "现在把清单内每盏灯关闭，清单外全部保持原状。",
        None: "原话没有要求现在统一操作这个准确范围。",
    }
    return state, "把员工原话完整落实到这份清单，需要做哪件事？", options


def named_effect_questions(question):
    """Make both the changed and preserved names explicit in each ordering."""
    state, prompt, _ = question
    result = []
    for step in (1, -1):
        selected = state["待核对的整组灯"][::step]
        other = state["其他灯"][::step]
        inside, outside = "、".join(selected), "、".join(other)
        context = {**state, "待核对的整组灯": selected, "其他灯": other}
        result.append((context, prompt, {
            "turn_on": f"现在打开{inside}，{outside}维持原样。",
            "turn_off": f"现在关闭{inside}，{outside}维持原样。",
            None: "其他。包括设备范围不符、不要动作、预约、询问或还有不同要求。",
        }))
    return result
