"""Isolated contrast between split verification and an independent family decision."""

import re
from unicodedata import normalize


def _key(text):
    return "".join(normalize("NFKC", text).casefold().split())


def series_for_proposal(raw, inventory, selected):
    """Return a bound series only for an unambiguous, complete strict subset."""
    if len(selected) < 2 or len(selected) >= len(inventory):
        return None
    if not all(isinstance(label, str) and _key(label) for label in inventory):
        raise ValueError("Missing inventory name")
    if len(set(map(_key, inventory))) != len(inventory) or len(set(selected)) != len(selected):
        return None
    if not set(selected) <= set(inventory):
        raise ValueError("Unknown proposal member")
    text = _key(raw)
    if any(_key(label) in text for label in inventory) or "甲类设备" in text:
        return None
    groups = {}
    for label in inventory:
        name = re.sub(r"[\s_-]*[0-9]+$", "", label).strip()
        if name and name != label and _key(name) in text:
            groups.setdefault(name, set()).add(label)
    if len(groups) != 1:
        return None
    name, members = next(iter(groups.items()))
    if members != set(selected) or name not in raw:
        return None
    return name


def assess_family(raw, inventory, selected, proposal, learned_vote, score_pair):
    """An offline model vote. Never returns a different plan or an executable command."""
    name = series_for_proposal(raw, inventory, selected)
    if name is None or proposal not in ("turn_on", "turn_off"):
        return None
    if learned_vote != "only/" + proposal.removeprefix("turn_"):
        return False, 0
    fields = {"员工原话": raw, "灯具类别": name, "把这个类别称为甲类后的原话": raw.replace(name, "甲类设备")}
    question = "是否只操作甲类设备，其他设备都维持不变？"
    options = {"yes": "只动甲类设备", "no": "并非只动甲类设备"}
    votes, elapsed = score_pair((fields, question, options),
                               (fields, question, dict(reversed(list(options.items())))))
    left, right = votes
    return left == right == "yes", elapsed
