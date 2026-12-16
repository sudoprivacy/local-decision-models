"""Score the whole request's scope and each lamp's power goal in one decision template."""

import json
from math import isfinite

SCOPE = ("现在执行，整句都能由房间灯具开关完成", "约到以后或满足条件时再做",
         "解说、查询、转述或维持现状", "还要求其他设备、未知对象或其他属性")
POWER = ("没有指定改变这盏灯", "需要这盏灯处于开启状态", "需要这盏灯处于关闭状态")
SYMBOLS = ".+-"


def ballot(text, names):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty employee request")
    if not names or any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Distinct registered lamp names required")
    state = {"员工原话": text, "可直接开关的房间灯具": list(names)}
    items = [{"kind": "choice", "question": "整句话委托办理的事情是什么？必须考虑原话里的所有要求。",
              "options": list(SCOPE)}]
    items.extend({"kind": "choice", "question": f"原话给「{name}」指定了什么电源目标？",
                  "options": list(POWER)} for name in names)
    return {"state": json.dumps(state, ensure_ascii=False), "questions": items}


def shared_power_rows(state, questions, options):
    """Keep the scope prompt intact. Bind every subsequent readout to a distinct inventory row."""
    data = json.loads(state)
    names = data["可直接开关的房间灯具"]
    if not isinstance(names, list) or not 2 <= len(names) <= 13:
        raise ValueError("Expected a registered lamp group")
    original = ballot(data["员工原话"], names)["questions"]
    if (list(questions) != [q["question"] for q in original]
            or list(options) != [q["options"] for q in original]):
        raise ValueError("Only the complete ordered power form can share its answer key")
    legend = "\n".join(f"{letter}) {value}" for letter, value in zip("ABC", POWER, strict=True))
    header = f"\n[question] 按原话逐盏判断电源目标。未被要求操作的灯保持原状。\n[options]\n{legend}"
    return [(header if i == 0 else "") + f"\n[灯具] {json.dumps(name, ensure_ascii=False)}\n[decision]:"
            for i, name in enumerate(names)]


def supervised(text, names, scope, goals):
    row = ballot(text, names)
    if not 0 <= scope < len(SCOPE):
        raise ValueError("Invalid scope")
    if scope:
        if goals is not None:
            raise ValueError("Non-execution supervision is limited to scope")
        row["questions"] = row["questions"][:1]
        labels = [scope]
    else:
        if not goals or len(goals) != len(names) or set(goals) - set(SYMBOLS) or set(goals) == {"."}:
            raise ValueError("Incomplete execution label")
        labels = [scope] + [SYMBOLS.index(goal) for goal in goals]
    for q, label in zip(row["questions"], labels, strict=True):
        q["gold"] = label
    return row


def model_request(row):
    items = row["questions"]
    return {"messages": [{"role": "user", "content": row["state"]}],
            "kinds": [q["kind"] for q in items],
            "questions": [q["question"] for q in items], "options": [q["options"] for q in items]}


def decision(content, names):
    if isinstance(content, str):
        content = json.loads(content)
    if len(content) != 1 + len(names):
        raise ValueError("Incomplete multi-question decision")
    indices = []
    for item, labels in zip(content, [SCOPE] + [POWER] * len(names), strict=True):
        probs = item["probs"]
        if len(probs) != len(labels) or any(not isfinite(v) or not 0 <= v <= 1 for v in probs):
            raise ValueError("Invalid decision distribution")
        if abs(sum(probs) - 1) > 1e-4:
            raise ValueError("Unnormalized decision")
        best = max(probs)
        indices.append(probs.index(best) if probs.count(best) == 1 else None)
    scope, *members = indices
    projected = None if None in members else "".join(SYMBOLS[i] for i in members)
    return scope, projected, projected if scope == 0 and projected and set(projected) != {"."} else None
