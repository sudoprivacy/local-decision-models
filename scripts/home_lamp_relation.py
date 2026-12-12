"""Model questions for selecting registered lamps by inclusion or exclusion."""

import hashlib
import itertools
import json
import re


RELATIONS = {
    "all": "所有登记灯具一起改变，不留例外。",
    "only": "只改变点名的灯具，未点名的保持原状。",
    "except": "给点名的灯具保留原状，改变其余灯具。",
    "none": "当前没有明确要求操作灯具，包括教程、暂缓、以后再做。",
}


def reference_options(names, *, display=None):
    """Index possible references from the inventory independently of the command."""
    if not names or len(set(names)) != len(names) or any(not name for name in names):
        return None
    # Reject before expanding O(n²) pairs when they cannot fit the scoring head.
    if 1 + len(names) + len(names) * (len(names) - 1) // 2 > 16:
        return None
    if display is None:
        display = {name: name for name in names}
    options = {(name,): display[name] for name in names}
    families = {}
    for name in names:
        family = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if family:
            families.setdefault(family, []).append(name)
    for family, members in families.items():
        if len(members) > 1:
            key = tuple(sorted(members))
            options[key] = family + "这一类（" + "、".join(display[n] for n in key) + "）"
    for pair in itertools.combinations(names, 2):
        key = tuple(sorted(pair))
        options.setdefault(key, "、".join(display[n] for n in key))
    options[()] = "没有单独点名或指向不明确"
    return options if len(options) <= 16 else None


def relation_questions(text, names, references):
    state = {"员工原话": text, "已登记灯具": names}
    return [
        (state, "只判断这句话现在要求用哪条规则选择灯具，不判断开还是关。", RELATIONS),
        (state, "原话特别点名了哪一盏、哪一类或哪几盏灯？被要求保持原状的灯也算点名。", references),
    ]


def resolve(names, relation, reference):
    if relation == "all":
        return set(names)
    if relation == "only":
        return set(reference)
    if relation == "except" and reference:
        return set(names).difference(reference)
    return set()


def partition_question(text, first, second, action, reverse):
    if action not in ("turn_on", "turn_off"):
        raise ValueError("Expected absolute lamp power")
    change = "打开" if action == "turn_on" else "关闭"

    def plan(changed, kept):
        return f"{change}【{'、'.join(changed)}】，保持【{'、'.join(kept)}】原来的开关状态。"

    options = {
        "first": plan(first, second),
        "second": plan(second, first),
        "none": "两种方案都不完整或不准确，或现在不用操作。",
    }
    if reverse:
        options = {"none": options["none"], "first": options["first"], "second": options["second"]}
    return {"员工原话": text}, "如果实际执行，只能选哪一份完整方案？逐一核对要动和要保留的灯。", options


def review_group_partition(text, room, selected, vote):
    """Check both sides of a proposed proper subset before offering it for confirmation."""
    from home_room_selection import room_power_groups

    if selected.get("target") != "group" or selected.get("action") not in ("turn_on", "turn_off"):
        return selected
    devices = [r for r in room["devices"] if r["product_type"] == 3]
    names = {r["label"]: r.get("display_name", r["label"]) for r in devices}
    proposed = selected["members"]
    if set(proposed) == set(names) and len(proposed) == len(names):
        return selected
    elapsed = selected["inference_ms"]

    def clarify():
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}

    if (not proposed or len(proposed) != len(set(proposed)) or not set(proposed) <= names.keys()
            or len(devices) != len(names) or len(set(names.values())) != len(names)):
        return clarify()
    changed = [names[key] for key in sorted(proposed)]
    other = [key for key in names if key not in proposed]
    kept = [names[key] for key in other]
    action = selected["action"]
    votes, cost = vote((partition_question(text, changed, kept, action, False),
                        partition_question(text, kept, changed, action, True)))
    elapsed += cost
    result = tuple(votes)
    if result == ("first", "second"):
        return {**selected, "inference_ms": elapsed}
    if result != ("second", "first") or len(other) < 2:
        return clarify()
    wanted = set(other)
    for group, rows in room_power_groups(room).items():
        if wanted == {r["label"] for r in rows}:
            return {**selected, "group": group, "members": other, "inference_ms": elapsed}
    if len(names) > 13:
        return clarify()
    return {**selected, "group": subset_key(names, wanted), "members": other, "inference_ms": elapsed}


def subset_key(lamps, selected_labels):
    """Describe an exact subset by positions in the sorted, identified lamp inventory."""
    inventory = sorted(lamps.items())
    if not 2 <= len(selected_labels) < len(inventory) <= 13 or not selected_labels <= lamps.keys():
        raise ValueError("Expected a proper multi-lamp selection")
    if len(set(lamps.values())) != len(lamps):
        raise ValueError("Duplicated lamp name")
    wire = json.dumps(inventory, ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(wire).hexdigest()[:24]
    bits = sum(1 << index for index, (label, _) in enumerate(inventory) if label in selected_labels)
    return f"选定灯具/{digest}/{bits:x}"
