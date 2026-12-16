"""Offline ballot for names mentioned together, individually, and the remainder.

Only names from the supplied inventory participate in indexing. Whether a
reference is a target, an exception or just text is entirely a model decision.
"""
from dataclasses import dataclass
import json
import re

from joint_lamp_decision import POWER, SCOPE, SYMBOLS, decision, model_request


@dataclass(frozen=True)
class Part:
    refs: tuple[str, ...]
    names: tuple[str, ...]


def partitions(text, names):
    if not isinstance(text, str) or not text.strip() or not 2 <= len(names) <= 13:
        raise ValueError("Expected original request and registered lamp roster")
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Each registered lamp must have a distinct name")
    # Device identities are independent of the order of network discovery.
    index = {n: (n,) for n in names}
    families = {}
    for n in names:
        stem = re.sub(r"[\s_-]*[0-9]+$", "", n).strip()
        if stem and stem != n:
            families.setdefault(stem, []).append(n)
    for stem, members in families.items():
        if len(members) < 2:
            continue
        if stem in index:
            raise ValueError("Ambiguous family and device name")
        index[stem] = tuple(sorted(members))
    refs = {n: [] for n in names}
    # Take the longest registered name at a position. Keep all overlapping
    # group memberships across distinct mentions, including a specific exception.
    pattern = "|".join(re.escape(n) for n in sorted(index, key=lambda n: (-len(n), n)))
    order = {}
    for match in re.finditer(pattern, text):
        alias = match.group()
        if match.end() < len(text) and text[match.end()].isdecimal():
            raise ValueError("Unresolved numeric reference")
        if alias in order:
            continue
        order[alias] = len(order)
        for n in index[alias]:
            refs[n].append(alias)
    parts = {}
    for n in sorted(names):
        parts.setdefault(tuple(refs[n]), []).append(n)
    keys = sorted(parts, key=lambda key: (not key, tuple(order[x] for x in key)))
    return tuple(Part(k, tuple(parts[k])) for k in keys)


def ballot(text, names):
    groups = partitions(text, names)
    state = {"员工原话": text, "可直接开关的房间灯具": list(names)}
    questions = [{"kind": "choice", "question": "整句话委托办理的事情是什么？必须考虑原话里的所有要求。",
                  "options": list(SCOPE)}]
    for group in groups:
        title = ("原话提到「" + "、".join(group.refs) + "」" if group.refs else
                 "其余未点名的灯" if len(groups) > 1 else "整个房间的灯")
        names_text = json.dumps(group.names, ensure_ascii=False)
        questions.append({"kind": "choice", "question": f"{title}。只看 {names_text}，这一组的电源目标是什么？",
                          "options": [opt.replace("这盏灯", "这组灯") for opt in POWER]})
    return {"state": json.dumps(state, ensure_ascii=False), "questions": questions}


def labeled(text, names, scope, want):
    row = ballot(text, names)
    if type(scope) is not int or not 0 <= scope < len(SCOPE) or (scope != 0) != (want is None):
        raise ValueError("Inconsistent request scope")
    if not scope and (not isinstance(want, str) or len(want) != len(names) or set(want) - set(SYMBOLS)
                      or set(want) == {"."}):
        raise ValueError("Missing or invalid lamp plan")
    goals = dict(zip(names, want or "." * len(names), strict=True))
    row["questions"][0]["gold"] = scope
    for item, group in zip(row["questions"][1:], partitions(text, names), strict=True):
        choices = {goals[n] for n in group.names}
        if len(choices) != 1:
            raise ValueError("Cannot express this plan using the indexed references")
        item["gold"] = SYMBOLS.index(choices.pop())
    return row


def paired_questions(text, names):
    return [model_request(ballot(text, order)) for order in (names, names[::-1])]


def score_views(text, names, contents):
    groups = partitions(text, names)
    if len(contents) != 2:
        raise ValueError("Both views are required")
    views = []
    for content in contents:
        scope, members, plan = decision(content, groups)
        expanded = None
        if members is not None:
            goals = {n: symbol for part, symbol in zip(groups, members, strict=True) for n in part.names}
            expanded = "".join(goals[name] for name in names)
        views.append({"scope": scope, "members": expanded, "plan": expanded if plan else None})
    left, right = [v["plan"] for v in views]
    return {"views": views, "stable": left if left == right else None, "order_changed": left != right}


def ordered_questions(text, names, order):
    """Use two opposite roster views, then project votes back to the caller's roster.

    Registered names index the questions. The model still decides which sets to
    change, their direction, and whether the request is immediate.
    """
    groups = partitions(text, names)
    if order not in ("reference", "name"):
        raise ValueError("Unknown inventory order")
    if len(groups) < 3:
        return paired_questions(text, names)
    roster = ([name for group in groups for name in group.names]
              if order == "reference" else sorted(names))
    return paired_questions(text, roster)
