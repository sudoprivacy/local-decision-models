"""Offline model review of a nominated lamp family, never an execution path."""
import re


def family_ballots(text, rows, selected):
    """Give the model the entire inventory and literal request, leaving direction open."""
    if not isinstance(text, str) or not text.strip() or not 2 <= len(selected) < len(rows) <= 13:
        raise ValueError("Expected a proper multi-lamp subset")
    names = {}
    types = {}
    for row in rows:
        key, name = row["label"], row.get("display_name")
        if (row["product_type"] != 3 or not name or not isinstance(name, str)
                or key in names or name in names.values()):
            raise ValueError("Expected unique lamp identities")
        names[key] = name
        kind = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if not kind:
            raise ValueError("Invalid lamp family")
        types.setdefault(kind, []).append(name)
    if not set(selected) <= names.keys() or len(set(selected)) != len(selected):
        raise ValueError("Invalid candidate identities")
    chosen = [name for key, name in names.items() if key in selected]
    matches = [kind for kind, members in types.items() if chosen == members]
    if len(matches) != 1:
        raise ValueError("Selection must name one exact registered family")
    family, = matches
    remaining = [name for key, name in names.items() if key not in selected]
    task = {"员工原话": text}
    nominated = {**task, "核对的灯具类别": family, "该类的所有设备": chosen, "其他灯": remaining}
    room = {**task, "房间灯具分类": types}
    choices = {key: "所有" + key for key in types if len(types[key]) >= 2}
    choices[None] = "房间全部灯、多种灯、单盏、排除成员、不是同一类的全体或没有立即操作"
    return family, (
        (room, "只按原话选。本次只要求同时开关哪一类的全部灯具？", choices),
        (nominated, "只改变这一类的电源，其他灯维持原状，能否完成原话要求的全部操作？", {
            "more": "范围不同、没有要求立即操作或还要求调整其他内容。",
            "exact": "完整符合。只给这一类全部成员设置相同的电源状态就够了。",
        }),
        (task, "需要立即执行的完整要求是哪种？", {
            "turn_on": "给指定的灯统一开灯，除此以外没有别的操作。",
            "turn_off": "给指定的灯统一关灯，除此以外没有别的操作。",
            "other": "不要求立刻动设备、还有其他要求、不同灯有不同动作或说不清楚。",
        }),
        (nominated, "员工明确委托现在对该类别实施哪一种操作？", {
            "other": "并未要求立刻这样操作，或者只有一部分需要改变。",
            "turn_off": "将所有" + family + "都关掉。",
            "turn_on": "将所有" + family + "都打开。",
        }),
    )


def corroborates(family, direction, votes):
    """Only evaluate an existing plan; the extra questions cannot nominate another plan."""
    if not family or direction not in ("turn_on", "turn_off"):
        return False
    return tuple(votes) == (family, "exact", direction, direction)
