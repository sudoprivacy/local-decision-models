"""Score an immediate multi-lamp power goal and disjoint parts of its membership together."""

from itertools import combinations

from home_lamp_relation import subset_key
from home_room_selection import room_power_groups


def lamp_block_questions(text, room):
    devices = room["devices"]
    lamps = {r["label"]: r.get("display_name", r["label"]) for r in devices if r["product_type"] == 3}
    if len(lamps) < 2 or len(set(lamps.values())) != len(lamps):
        return ()
    inventory = list(lamps.values())
    others = [r.get("display_name", r["label"]) for r in devices if r["product_type"] != 3]
    state = {"员工原话": text, "房间登记的灯": inventory, "房间其余设备": others}
    specs = [
        (state, "员工现在要求交付什么结果？结合整句话选择。", {
            "turn_on": "立即点亮多盏灯，所需的操作都是把电源打开。",
            "turn_off": "立即熄灭多盏灯，所需的操作都是把电源关闭。",
            "other": "其他请求，如一盏灯、其他设备、各自不同的操作、查询、调节、撤销或以后再做。",
        }),
        (state, "原话要求改变的那些灯，操作完成后应该是什么样？只考虑员工现在要做的事情。", {
            "turn_off": "本次要处理的灯全部熄灭。",
            "other": "没有共同的即时点亮或熄灭要求，或还要执行不同的动作。",
            "turn_on": "本次要处理的灯全部亮着。",
        }),
    ]
    labels = list(lamps)
    # Each question covers a disjoint pair, or three lights at the end for an odd total.
    while labels:
        count = 3 if len(labels) == 3 else 2
        block, labels = labels[:count], labels[count:]
        choices = {(): "这一栏没有一盏属于本次操作。"}
        for size in range(1, len(block) + 1):
            for selected in combinations(block, size):
                choices[selected] = "本栏操作：" + "、".join(lamps[key] for key in selected)
        choices["unknown"] = "原话没有明确的即时开关灯要求，或无法确定。"
        focus = dict(state, 本栏灯具=[lamps[key] for key in block])
        specs.append((focus, "全房名单分栏核对。只在本栏中，哪些灯属于这次要开关的对象？要求保留的灯须排除。", choices))
    return specs


def lamp_block_plan(text, room, score):
    """Return (proposal or None, elapsed). Other intents use the existing room route."""
    specs = lamp_block_questions(text, room)
    if not specs:
        return None, 0
    answers, elapsed = score(specs)
    answers = iter(answers)
    action = next(answers)
    if action == "other":
        return None, elapsed
    if action not in specs[0][2]:
        raise ValueError("Invalid multi-lamp intent")
    unclear = {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
    if next(answers) != action:
        return unclear, elapsed
    selected = []
    for answer, (_, _, options) in zip(answers, specs[2:], strict=True):
        if answer not in options:
            raise ValueError("Invalid selection within a lamp block")
        if answer == "unknown":
            return unclear, elapsed
        selected.extend(answer)
    if len(selected) < 2:
        return unclear, elapsed
    member_ids = set(selected)
    groups = room_power_groups(room)
    group = next((name for name, rows in groups.items() if {r["label"] for r in rows} == member_ids), None)
    if group is None:
        lamps = {r["label"]: r.get("display_name", r["label"]) for r in room["devices"] if r["product_type"] == 3}
        group = subset_key(lamps, member_ids)
    return {"target": "group", "action": action, "group": group, "members": selected, "inference_ms": elapsed}, elapsed
