"""Independent per-target intent check for offline comparisons. No text routing or model side effects."""

from .choice import questions

_LABELS = {
    "write": "确实要求改变该灯的状态（包括定时）",
    "query": "只查询该灯的实际状态，不执行控制",
    "leave": "保持不动、未要求操作、被否定、示例、说明或教程",
}


def category(action: str) -> str:
    if type(action) is not str:
        raise ValueError("unknown_operation")
    name, _, value = action.partition(":")
    limit = {"bright": 100, "delay_on": 86400, "delay_off": 86400}.get(name)
    if action in ("on", "off") or (
        limit
        and 1 <= len(value) <= 5
        and value.isascii()
        and value.isdecimal()
        and not value.startswith("0")
        and int(value) <= limit
    ):
        return "write"
    if action == "read":
        return "query"
    if action == "preserve":
        return "leave"
    raise ValueError("unknown_operation")


def intent_questions(text, names, *, reverse=False):
    """No proposed action or reference supplied. An intent may veto but never create a write."""
    codes = tuple(reversed(_LABELS) if reverse else _LABELS)
    return [
        (
            state,
            {
                "kind": "choice",
                "question": "逐台判断说话目的。用户要实际控制指定灯具、仅查状态，还是不操作它？写示例和学习用法也属于不操作。",
                "options": [_LABELS[k] for k in codes],
            },
            codes,
        )
        for state, _, _ in questions(text, names, reverse=reverse)
    ]


def agreement(action_votes, intent_votes, expected):
    """Both permutations of both tasks must cover exactly the same reviewed targets."""

    expected = tuple(expected)
    if len(set(expected)) != len(expected):
        return None

    def strict_pair(votes):
        votes = list(votes)
        n = len(expected)
        if not n or len(votes) != 2 * n:
            return None
        a, b = dict(votes[:n]), dict(votes[n:])
        if set(a) != set(expected) or a != b or None in a.values():
            return None
        return a

    actions, intents = strict_pair(action_votes), strict_pair(intent_votes)
    if not actions or not intents:
        return None
    if any(category(op) != intents[key] for key, op in actions.items()):
        return None
    return actions
