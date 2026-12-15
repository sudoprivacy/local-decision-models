"""Ask which registered lamps should turn on and which should turn off in a single model batch."""

from home_lamp_relation import reference_options
from home_room_selection import room_power_groups


def power_catalog(names, demo_name=None):
    """Map each distinct registered subset to one option. Preserve the original path if it cannot fit."""
    if not 2 <= len(names) <= 13:
        return None
    if any(not isinstance(name, str) or not name.strip() for name in names):
        return None
    if len(set(names)) != len(names):
        return None
    rows = [{"label": name, "display_name": name, "product_type": 3} for name in names]
    groups = room_power_groups({"devices": rows})
    options = {}
    display = {name: f"{name}（演示灯）" if name == demo_name else name for name in names}
    for title, members in groups.items():
        ids = tuple(sorted(row["label"] for row in members))
        options.setdefault(ids, f"{title}（{'、'.join(display[s] for s in ids)}）")
    explicit = reference_options(names, display=display)
    if explicit is None:
        return None
    for ids, title in explicit.items():
        if ids:
            options.setdefault(tuple(sorted(ids)), title)
    if len(options) >= 16:
        return None
    return options


def directional_sets(text, names, batch, *, demo_name=None):
    """Return per-member power goals in the exact inventory order, or delegate oversized catalogs."""
    catalog = power_catalog(names, demo_name)
    if catalog is None:
        return None
    state = {"员工原话": text, "本房间登记的灯具": list(names)}
    specs = []
    for goal in ("打开", "关闭"):
        choices = {(): f"没有灯需要现在{goal}。", **catalog}
        prompt = f"根据完整原话，哪一组灯被明确要求现在{goal}？禁止、保持、询问或预约的灯不计入。"
        specs.append((state, prompt, choices))
    votes, elapsed = batch(specs)
    on, off = votes
    if (on and on not in catalog) or (off and off not in catalog):
        raise ValueError("Power decision is outside the registered catalog")
    if on is None or off is None or set(on) & set(off) or not (on or off):
        return ["unclear"] * len(names), elapsed
    return ["turn_on" if name in on else "turn_off" if name in off else "preserve" for name in names], elapsed


def recover_power_group(text, snapshot, choose_pair, *, complete_plan=False):
    """Only suggest a uniform set of two or more registered lamps from a complete room."""
    from home_lamp_relation import subset_key

    lamps = [row for row in snapshot["devices"] if row["product_type"] == 3]
    names = [row.get("display_name", row["label"]) for row in lamps]
    demo = [name for row, name in zip(lamps, names, strict=True) if row.get("demo_lamp")]
    scored = directional_sets(text, names, choose_pair, demo_name=demo[0] if len(demo) == 1 else None)
    directions, elapsed = scored if scored is not None else (["unclear"] * len(lamps), 0)
    actions = {value for value in directions if value != "preserve"}
    members = [row["label"] for row, goal in zip(lamps, directions, strict=True) if goal != "preserve"]
    if len(actions) == 1 and actions <= {"turn_on", "turn_off"} and len(members) >= 2:
        action, = actions
    elif complete_plan:
        from home_lamp_group_menu import complete_plan_question

        question = complete_plan_question(text, snapshot)
        if question is None:
            return None, elapsed
        votes, cost = choose_pair([question])
        elapsed += cost
        selection, = votes
        if selection is None:
            return None, elapsed
        if selection not in question[2]:
            raise ValueError("Unknown group power plan")
        chosen_labels, action = selection
        members = [row["label"] for row in lamps if row["label"] in chosen_labels]
    else:
        return None, elapsed
    labels = set(members)
    for name, group in room_power_groups(snapshot).items():
        if {row["label"] for row in group} == labels:
            break
    else:
        bindings = {row["label"]: name for row, name in zip(lamps, names, strict=True)}
        name = subset_key(bindings, labels)
    return {"action": action, "target": "group", "group": name, "members": members}, elapsed
