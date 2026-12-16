"""Model questions for selecting registered lamps by inclusion or exclusion."""

import hashlib
import itertools
import json
import re


RELATIONS = {
    "all": "房间内所有种类的灯都要操作。",
    "only": "只对指定灯或指定类型操作，即使包括了这一类的所有灯。",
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


def operated_lamp_question(text, names, references):
    """When the model chose inclusion, ask for the action set, not all mentions."""
    state = {"员工原话": text, "已登记灯具": names}
    return state, "本次要操作哪一盏、哪一类或哪几盏灯？不要选要求保持原状的灯。", references


def resolve(names, relation, reference):
    if relation == "all":
        return set(names)
    if relation == "only":
        return set(reference)
    if relation == "except" and reference:
        return set(names).difference(reference)
    return set()


def family_scope_review(text, names, selected):
    """Build an independent menu without marking the proposed set as preferred.

    Include every possible multi-lamp set, not just the named groups. Five
    lamps already require more than the head's sixteen available choices.
    """
    if not 3 <= len(names) <= 4 or len(set(names)) != len(names):
        return None
    by_name = {}
    for name in names:
        family = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if family:
            by_name.setdefault(family, []).append(name)
    families = {frozenset(values): key for key, values in by_name.items() if len(values) > 1}
    if len(selected) >= len(names) or frozenset(selected) not in families:
        return None
    choices = {}
    for length in range(len(names), 1, -1):
        for group in itertools.combinations(names, length):
            key = frozenset(group)
            inside = "、".join(group)
            if length == len(names):
                description = "全部灯具（" + inside + "）"
            elif key in families:
                description = "所有" + families[key] + "（" + inside + "）"
            elif length == len(names) - 1:
                outside, = (n for n in names if n not in key)
                description = "保留" + outside + "，改变其余灯"
            else:
                description = "只操作" + inside
            choices[key] = description
    choices[frozenset()] = "其他，单灯或不执行"
    return ({"员工原话": text, "已登记灯具": names}, "原话要求同时操作的灯是哪一组？", choices), {
        family: [n for n in names if n in key] for key, family in families.items()
    }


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
