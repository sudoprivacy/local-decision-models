"""Speculative model votes can route a turn, never approve a hardware write."""


def count_question(text, names):
    return ({"员工原话": text, "登记照明": list(names)},
            "按整句话，用户要同时改变多盏灯的开关，还是只改一盏或另有要求？只看需要操作的灯，不计要保留的灯。",
            {"group": "现在对两盏或更多灯统一开或关，包括指定一类、点名多盏和排除某些灯后操作其余",
             "other": "只需操作一盏灯，没有要求现在操作，或整句话不能只靠同时开关多盏灯完成"})


def forecast(option_votes, text, names, scope, category):
    """Keep the request-purpose decision upstream and exact-set review downstream."""
    votes, ms = option_votes((scope, count_question(text, names), category), "default")
    votes = iter(votes)
    primary = next(votes)
    if type(primary) is not bool:
        raise ValueError("Missing scope decision")
    size = next(votes)
    if size not in {"group", "other"}:
        raise ValueError("Missing inventory scope decision")
    if not primary and size != "group":
        return "ordinary", None, ms
    kind = next(votes)
    if kind not in category[2]:
        raise ValueError("Missing device class decision")
    if primary:
        return "primary", kind, ms
    # A secondary vote can request the old single-lamp membership check early.
    # It cannot override that check, expand to a non-lamp or select a device.
    return ("corroborate", kind, ms) if kind == "lamp" else ("ordinary", None, ms)
