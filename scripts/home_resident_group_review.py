"""Independently score immediate uniform lamp power from the original employee message."""
import json
import socket
from datetime import datetime


SCHEMA = "residential.room.group_power_plan.v1"


def validate_inventory(frame):
    if not isinstance(frame, dict) or set(frame) != {"observed_at", "lamps"}:
        raise ValueError("Expected an observation time and the complete lamp list")
    stamp = frame["observed_at"]
    if not isinstance(stamp, str) or datetime.fromisoformat(stamp).tzinfo is None:
        raise ValueError("Missing observation time zone")
    lamps = frame["lamps"]
    if not isinstance(lamps, list) or not 2 <= len(lamps) <= 13:
        raise ValueError("Expected 2 to 13 registered lamps")
    if any(not isinstance(row, dict) or set(row) != {"label", "name"} for row in lamps):
        raise ValueError("Expected registered lamp labels and names")
    for field in ("label", "name"):
        values = [lamp[field] for lamp in lamps]
        if (any(not isinstance(v, str) or not v.strip() or len(v) > 128 or not v.isprintable() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("Ambiguous lamp inventory")


def review_questions(text, lamps):
    from home_room_selection import lamp_member_question, room_power_groups

    names = [r["name"] for r in lamps]
    rows = [{"product_type": 3, "label": n, "display_name": n} for n in names]
    families = {k: [r["label"] for r in group] for k, group in room_power_groups({"devices": rows}).items()
                if 1 < len(group) < len(rows)}
    state = {"员工原话": text, "本房间登记的所有灯": names, "房间登记灯组": families}
    effects = {"on": "要求现在点亮指定的灯。", "off": "要求现在熄灭指定的灯。",
               "keep": "要求维持现状，或禁止做某件事。", "other": "预约、咨询、转述、混合操作或其他要求。"}
    specs = [(state, "只考虑员工完整原话。这次要求对所指的灯做哪一种统一操作？", effects)]
    for name in names:
        member_state, question, options = lamp_member_question(text, names, name)
        specs.append(({**state, **member_state}, question, options))
    return specs


def agreed_goals(lamps, forward, reverse):
    def read(order, votes):
        direction, *members = votes
        targets = {"turn_on": "on", "turn_off": "off", "preserve": "keep"}
        if direction not in ("on", "off") or any(v not in targets for v in members):
            return {}
        goals = {row["label"]: targets[v] for row, v in zip(order, members, strict=True)}
        if list(goals.values()).count(direction) < 2 or set(goals.values()) - {direction, "keep"}:
            return {}
        return goals

    goals = read(lamps, forward)
    return goals if goals and goals == read(lamps[::-1], reverse) else {}

def trained_group_review(path, text, frame):
    """Ask the private trained role on this host and check its complete, correlated response."""
    payload = json.dumps({"text": text, "observation": frame}, ensure_ascii=False).encode() + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(12)
        conn.connect(str(path))
        conn.sendall(payload)
        with conn.makefile("rb") as reply:
            body = reply.readline(32769)
    if len(body) > 32768 or not body.endswith(b"\n"):
        raise ValueError("Incomplete trained group result")
    result = json.loads(body)
    if (not isinstance(result, dict) or result.get("schema") != SCHEMA
            or result.get("model") != "home-decision-9b" or result.get("mode") != "advice"
            or result.get("executed") is not False or result.get("observed_at") != frame["observed_at"]
            or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0):
        raise ValueError("Unexpected trained group result")
    goals = result.get("goals")
    if result.get("scope") == "unverified" and goals == {}:
        return result
    labels = {row["label"] for row in frame["lamps"]}
    if (result.get("scope") != "immediate" or not isinstance(goals, dict) or set(goals) != labels
            or any(value not in ("on", "off", "keep") for value in goals.values())):
        raise ValueError("Trained group result has incomplete or unknown lamp goals")
    return result
