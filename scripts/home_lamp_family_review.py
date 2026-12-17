"""Re-evaluate a disputed group against the registered families. No dispatch."""

import itertools

from home_lamp_relation import reference_options, relation_questions


def _menu(text, names, families):
    """Offer every multi-lamp subset, independently of the proposed family."""
    choices = {}
    for size in range(len(names), 1, -1):
        for group in itertools.combinations(names, size):
            key = frozenset(group)
            inside = "、".join(group)
            if size == len(names):
                description = "全部灯具（" + inside + "）"
            elif key in families:
                description = "所有" + families[key] + "（" + inside + "）"
            elif size == len(names) - 1:
                outside, = (n for n in names if n not in key)
                description = "保留" + outside + "，改变其余灯"
            else:
                description = "只操作" + inside
            choices[key] = description
    choices[frozenset()] = "其他，单灯或不执行"
    return {"员工原话": text, "已登记灯具": names}, "原话要求同时操作的灯是哪一组？", choices


def review_family(text, groups, rejected, direction, member_votes, paired):
    """Only narrow a rejected whole-room choice or recheck the same named family."""
    rows = groups.get("全部灯具", ())
    # Five lamps need 27 options, beyond the sixteen-slot head.
    if not 3 <= len(rows) <= 4 or direction not in ("turn_on", "turn_off"):
        return None, 0
    names = [row.get("display_name", row["label"]) for row in rows]
    display = {n: n + "（办公室演示灯）" if row.get("demo_lamp") is True else n
               for row, n in zip(rows, names, strict=True)}
    references = reference_options(names, display=display)
    if not references or sum(row.get("demo_lamp") is True for row in rows) > 1:
        return None, 0
    families = {frozenset(row["display_name"] for row in members): key.removeprefix("全部")
                for key, members in groups.items() if key.startswith("全部") and 2 <= len(members) < len(rows)}
    if not families or (rejected != "全部灯具" and rejected not in {"全部" + n for n in families.values()}):
        return None, 0
    scope, reference = relation_questions(text, list(display.values()), references)
    rules = {**scope[2], "all": "房间内所有种类的灯都要操作。",
             "only": "只对指定灯或指定类型操作，即使包括了这一类的所有灯。"}
    votes, elapsed = member_votes([(scope[0], scope[1], rules), reference])
    ordered = iter(votes)
    if next(ordered) != "only":
        return None, elapsed
    chosen = frozenset(next(ordered))
    if chosen not in families:
        return None, elapsed
    selected = "全部" + families[chosen]
    if rejected not in ("全部灯具", selected):
        return None, elapsed
    inventory = {name: [n for n in names if n in key] for key, name in families.items()}
    state = {"员工原话": text, "待核对设备类别": "灯具", "选中的组": selected,
             "将被操作的全部设备": inventory[families[chosen]],
             "其余会保持原状的灯": [n for n in names if n not in chosen], "登记的同类灯具": inventory}
    partition = (state, "同时检查操作清单和保持清单。这样划分房间内每一盏灯，是否与员工原话完全一致？",
                 {"exact": "两栏都正确。需要动的灯全部列在操作栏，要求保留的灯全部列在保持栏。",
                  "different": "至少一盏灯分错了栏，或者员工并没有明确要求现在操作这组灯。"})
    answers, cost = paired(partition, _menu(text, names, families))
    elapsed += cost
    check, complete = answers
    if check != "exact" or complete != chosen:
        return None, elapsed
    # Do not turn a compound request into a partial operation.
    kind = ({"员工原话": text, "要一起改变电源的灯": inventory[families[chosen]]},
            "仅同时开关这些灯能否完成员工委托的全部任务？",
            {"complete": "能，本次只要求这些灯做同一个电源动作。",
             "other": "不能，另有其他任务、范围不符、不同动作，或没有直接委托现在执行。"})
    pure = ({"员工原话": text}, "对要求操作的灯，用户的电源动作是？",
            {"turn_off": "关掉", "turn_on": "打开", "unclear": "非单纯开关灯"})
    answers, cost = paired(kind, pure)
    scope_kind, operation = answers
    if operation != direction or scope_kind != "complete":
        return None, elapsed + cost
    return selected, elapsed + cost
