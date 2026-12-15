"""Add numbered lamp families from the registered inventory to a joint decision ballot."""
import json
import re


def with_family_context(row, names, mode):
    if mode == "plain":
        return row
    if mode not in ("state", "question"):
        raise ValueError("Unknown family context layout")
    families = {}
    for name in names:
        label = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if label:
            families.setdefault(label, []).append(name)
    groups = {key: sorted(members) for key, members in families.items() if len(members) > 1}
    if not groups:
        return row
    state = json.loads(row["state"])
    if state["可直接开关的房间灯具"] != list(names):
        raise ValueError("Different inventory in model ballot")
    if mode == "state":
        state["同类灯具及完整成员"] = groups
        return {**row, "state": json.dumps(state, ensure_ascii=False)}
    membership = {name: key for key, members in groups.items() for name in members}
    scope, *questions = row["questions"]
    items = [scope]
    for name, q in zip(names, questions, strict=True):
        if name in membership:
            key = membership[name]
            q = {**q, "question": f"「{name}」属于{key}，同类灯有{'、'.join(groups[key])}。{q['question']}"}
        items.append(q)
    return {**row, "questions": items}
