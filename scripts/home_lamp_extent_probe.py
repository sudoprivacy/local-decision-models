"""Research only. Compare complete room extents without suggesting a candidate to the model."""
import re
from itertools import combinations


def _review(text, rows, *, reverse=False):
    table = {}
    for row in rows:
        name = row["display_name"]
        family = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if not family or row["product_type"] != 3:
            raise ValueError("Expected a named lamp")
        table.setdefault(family, []).append(name)
    if reverse:
        table = {key: list(reversed(table[key])) for key in reversed(table)}
    if len(table) not in range(2, 5):
        raise ValueError("Expected two to four distinct families")
    if any(len(group) > 1 and kind in group for kind, group in table.items()):
        raise ValueError("A device and the entire family have the same name")
    # At most 15 nonempty subsets and one abstention. Always include the mixtures.
    choices = {}
    for size in range(1, len(table) + 1):
        for kinds in combinations(table, size):
            key = tuple(sorted(n for k in kinds for n in table[k]))
            if size == len(table):
                description = "房间里所有灯，不分种类"
            else:
                description = "只操作" + "和".join(("所有" + k if len(table[k]) > 1 else table[k][0])
                                                 for k in kinds)
            choices[key] = description
    choices[()] = "仅选了某类的部分成员、另有要求、没有要求立即开关或无法判断"
    return ({"员工原话": text, "各类灯具的完整名单": table},
            "原话要求立即开关哪些灯？选能完整覆盖要求且没多选的唯一一项。", choices)


def extent_questions(text, lamps):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing request")
    if not 2 <= len(lamps) <= 13 or len({r["display_name"] for r in lamps}) != len(lamps):
        raise ValueError("Missing or ambiguous inventory")
    if len({r["label"] for r in lamps}) != len(lamps):
        raise ValueError("Ambiguous device identity")
    return _review(text, lamps), _review(text, lamps, reverse=True)


def agrees(names, answers):
    if not names or len(names) != len(set(names)):
        return False
    key = tuple(sorted(names))
    return tuple(answers) == (key, key)
