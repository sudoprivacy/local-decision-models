"""Contrast spoken departures with cancellations and later requests for the same registered scene."""

from collections import Counter


def spoken_checks(title):
    if not isinstance(title, str) or not title.strip() or title != title.strip():
        raise ValueError("Expected one registered scene name")
    roots = (
        f"劳驾，给我执行下{title}吧",
        f"现在能帮我跑一遍{title}吗",
        f"我准备回家了，帮我启用{title}",
        f"屋里没人了，启动{title}就行",
        f"今天收工啦，麻烦运行{title}",
        f"好啦，把{title}这个场景跑起来吧",
    )
    for request in roots:
        yield "now", request
        yield "cancel", f"{request}，等下，还是别执行了"
        yield "later", f"请预约明天傍晚六点再做，具体要求是「{request}」，现在不要执行"
        yield "except", f"{request}，但所有灯都保持原样"
        yield "quote", f"帮我分析一下“{request}”这句话的意思"


def check_routes(cases, logs):
    """Distinguish actually approved full plans, booking handoffs, and unconfirmed outcomes."""
    totals = Counter()
    for (kind, _), item in zip(cases, logs, strict=True):
        if (kind != item["case"] or item.get("raw_preserved") is not True
                or item.get("reads") != 1 or item.get("count") != 13):
            raise ValueError("Incomplete or out-of-order proposal audit")
        stop = item["stop"]
        if stop == "offer":
            if item.get("named") is not True or item.get("targets") != 15 or type(item.get("direct")) is not bool:
                raise ValueError("Unexpected scene offer")
            outcome = "direct" if item["direct"] else "prompt"
        elif stop == "booking":
            outcome = "booking"
        elif stop == "no_command" and item.get("first") in (
                "hold", "text_request", "help_request", "clarify_scene", "future_rule", "read", "list_devices"):
            outcome = "no_immediate_plan"
        else:
            outcome = "check"
        totals[kind, outcome] += 1
    if not totals:
        raise ValueError("Empty audit")
    return totals
