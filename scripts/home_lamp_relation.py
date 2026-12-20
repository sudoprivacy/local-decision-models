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


def reference_options(names, *, display=None, compact_combinations=False):
    """Index possible references from the inventory independently of the command."""
    if not names or len(set(names)) != len(names) or any(not name for name in names):
        return None
    # Reject before expanding O(n²) pairs when they cannot fit the scoring head.
    if 1 + len(names) + len(names) * (len(names) - 1) // 2 > 16:
        return None
    if display is None:
        display = {name: name for name in names}
    if compact_combinations and any(display[name] != name for name in names):
        # The roster and every singleton still show the registered demo role.
        # Only the repeated role suffix in combinations is omitted. Keep the
        # original ballot if any option would acquire an ambiguous label.
        original = reference_options(names, display=display)
        if original is None:
            return None
        plain = reference_options(names)
        packed = {group: plain[group] if len(group) > 1 else label for group, label in original.items()}
        return packed if len(set(packed.values())) == len(packed) else original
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


def relation_questions(text, names, references, *, roster_in_choices=False):
    state = {"员工原话": text, "已登记灯具": names}
    # Omit a duplicate list only when the second question already presents
    # every registered name and role as a distinct choice in the same order.
    reference_state = state
    if roster_in_choices and names:
        singles = [label for group, label in references.items() if len(group) == 1]
        if singles == list(names) and len(set(singles)) == len(singles):
            reference_state = {"员工原话": text}
    return [
        (state, "只判断这句话现在要求用哪条规则选择灯具，不判断开还是关。", RELATIONS),
        (reference_state, "原话特别点名了哪一盏、哪一类或哪几盏灯？被要求保持原状的灯也算点名。", references),
    ]


def resolve(names, relation, reference):
    if relation == "all":
        return set(names)
    if relation == "only":
        return set(reference)
    if relation == "except" and reference:
        return set(names).difference(reference)
    return set()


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
