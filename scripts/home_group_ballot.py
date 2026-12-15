"""Ask for a power goal and an exact registered group in one independent model batch."""

from home_room_selection import room_power_groups


def group_ballot(text, snapshot):
    """Build all alternatives from the inventory without matching any part of the request."""
    lamps = [r for r in snapshot["devices"] if r["product_type"] == 3]
    labels = [r["label"] for r in lamps]
    names = [r.get("display_name") or r["label"] for r in lamps]
    if not 2 <= len(lamps) <= 13 or len(set(labels)) != len(lamps) or len(set(names)) != len(lamps):
        return None
    lookup = dict(zip(labels, names, strict=True))
    choices = {}
    seen = set()
    for group, rows in room_power_groups({"devices": lamps}).items():
        members = tuple(r["label"] for r in rows)
        selected = frozenset(members)
        if len(members) < 2 or selected in seen:
            continue
        seen.add(selected)
        inside = "、".join(lookup[k] for k in members)
        outside = "、".join(lookup[k] for k in labels if k not in selected)
        if not outside:
            title = f"房间内所有灯都操作（{inside}），没有例外。"
        elif group.startswith("灯具保留："):
            title = f"除了{outside}以外的所有灯（{inside}）。"
        else:
            title = f"只操作{group}（{inside}），{outside}保持原状。"
        choices[(group, members)] = title
    if not choices or len(choices) >= 16:
        return None
    choices[None] = "没有符合的范围，或只操作单灯。"
    state = {"用户原话": text, "本房间的灯": names}
    directions = {
        "turn_on": "立即打开两盏或更多灯，未选中的灯保持不动。",
        "turn_off": "立即关闭两盏或更多灯，未选中的灯保持不动。",
        None: "其他要求，包括不操作、查询、禁止、预约、不同动作或单灯操作。",
    }
    return [
        (state, "原话现在要求对多盏灯统一执行什么开关动作？注意区分不让开灯与要求关灯。", directions),
        (state, "这次开关动作的准确范围是哪一组？保持原状的灯不计入。", choices),
    ]


def _votes(text, snapshot, batch):
    questions = group_ballot(text, snapshot)
    if questions is None:
        return None, None, 0
    answers, elapsed = batch(questions)
    direction, scope = answers
    if direction not in questions[0][2] or scope not in questions[1][2]:
        raise ValueError("Unknown group power answer")
    return direction, scope, elapsed


def score_ballot(text, snapshot, batch):
    """Measure the two raw choices in isolation. No execution authority is implied."""
    direction, scope, elapsed = _votes(text, snapshot, batch)
    if direction is None or scope is None:
        return None, elapsed
    group, labels = scope
    return {"target": "group", "action": direction, "group": group, "members": list(labels)}, elapsed


def member_positions(text, frame, review):
    """Validate a live reply, then separate the ordered predictions from its observation."""
    from home_resident_group_review import SCHEMA

    other = review(text, frame)
    if (other.get("schema") != SCHEMA or other.get("model") != "home-decision-9b"
            or other.get("executed") is not False or other.get("mode") != "advice"
            or other.get("observed_at") != frame["observed_at"]
            or type(other.get("inference_ms")) is not int or other["inference_ms"] < 0):
        raise ValueError("Mismatched independent room score")
    labels = [row["label"] for row in frame["lamps"]]
    goals = other.get("goals")
    if other.get("scope") != "immediate" or not isinstance(goals, dict) or set(goals) != set(labels):
        return (), other["inference_ms"]
    return tuple(goals[label] for label in labels), other["inference_ms"]


def checked_group(text, snapshot, batch, review, *, reuse_positions=None):
    """Use a registered group only when the independent per-lamp model agrees exactly."""
    from home_lamp_catalog_power import directional_sets
    from home_resident_group_review import validate_inventory

    direction, scope, elapsed = _votes(text, snapshot, batch)
    if scope is None:
        return None, elapsed
    lamps = [r for r in snapshot["devices"] if r["product_type"] == 3]
    group, labels = scope
    if any(r.get("online") is not True for r in lamps if r["label"] in labels):
        return None, elapsed
    frame = {"observed_at": snapshot["observed_at"], "lamps": [
        {"label": r["label"], "name": r.get("display_name") or r["label"]} for r in lamps
    ]}
    validate_inventory(frame)
    if direction is None:
        # The scope alone cannot justify an action. Ask for both explicit power sets.
        names = [e["name"] for e in frame["lamps"]]
        demo = [n for n, r in zip(names, lamps, strict=True) if r.get("demo_lamp")]
        result = directional_sets(text, names, batch, demo_name=demo[0] if len(demo) == 1 else None)
        if result is None:
            return None, elapsed
        votes, cost = result
        elapsed += cost
        goals = {r["label"]: v for r, v in zip(lamps, votes, strict=True) if v != "preserve"}
        if set(goals) != set(labels) or len(set(goals.values())) != 1:
            return None, elapsed
        direction = next(iter(goals.values()))
        if direction not in {"turn_on", "turn_off"}:
            return None, elapsed

    def predict():
        return member_positions(text, frame, review)

    if reuse_positions is None:
        positions, cost = predict()
    else:
        positions, cost = reuse_positions(text, frame["lamps"], predict)
    elapsed += cost
    power = "on" if direction == "turn_on" else "off"
    required = tuple(power if r["label"] in labels else "keep" for r in lamps)
    if positions != required:
        return None, elapsed
    return {"target": "group", "action": direction, "group": group, "members": list(labels)}, elapsed
