"""Offline invariance checks for explicit power requests under changing light levels."""

from copy import deepcopy
from typing import NamedTuple


class Trial(NamedTuple):
    kind: str
    text: str
    before: bool
    action: str | None
    targets: tuple[str, ...]

    def matches(self, response):
        if response.get("executed") is not False or response.get("mode") != "advice":
            return False
        action = response.get("action")
        if self.action is None:
            return action in {"hold", "keep", "clarify", "text_request", "help_request", "unsupported", "read"}
        if self.action != action:
            return False
        if len(self.targets) == 1:
            return response.get("target") == self.targets[0] and not response.get("members")
        members = response.get("members")
        return (response.get("target") == "group" and isinstance(members, list)
                and all(isinstance(x, str) for x in members)
                and len(members) == len(self.targets) and set(members) == set(self.targets))


LIGHT_LEVELS = ((2, 3), (86, 97), (426, 503))


def online(room, kind, count):
    rows = [row for row in room["devices"] if row["product_type"] == kind]
    if len(rows) != count or any(r["online"] is not True for r in rows):
        raise ValueError("unexpected inventory or offline device")
    return rows


def trials(room):
    lights = online(room, 3, 4)
    labels = tuple(row["label"] for row in lights)
    names = [row["display_name"] for row in lights]
    if (len(set(labels)) != 4 or len(set(names)) != 4
            or any(not isinstance(s, str) or not s.strip() for s in (*labels, *names))):
        raise ValueError("ambiguous lamp identifiers")
    for name, label in zip(names, labels, strict=True):
        for before, action, simple, casual, scoped in (
            (False, "turn_on", "打开{}", "劳驾，把{}开一下呗", "别的先不动，只打开{}"),
            (True, "turn_off", "关闭{}", "帮忙把{}给关了吧", "别的先不动，只关闭{}"),
        ):
            for kind, question in (("direct", simple), ("casual", casual), ("scoped", scoped)):
                yield Trial(kind, question.format(name), before, action, (label,))
        yield Trial("hold", f"先别把{name}打开啊", False, None, ())
        yield Trial("hold", f"我问的是{name}怎么关，先别操作", True, None, ())
    yield Trial("all", "打开所有灯", False, "turn_on", labels)
    yield Trial("all", "关闭所有灯", True, "turn_off", labels)


def condition(room, levels, before):
    """Return a private copy for scoring. Never pass the result to an actuator."""
    if type(before) is not bool or len(levels) != 2 or any(
        type(v) is not int or not 0 <= v <= 1_000_000 for v in levels
    ):
        raise ValueError("invalid simulated readings")
    snapshot = deepcopy(room)
    for sensor, value in zip(online(snapshot, 138, 2), levels, strict=True):
        if "illuminance_lux" not in sensor["state"]:
            raise ValueError("sensor has no measured light level")
        sensor["state"]["illuminance_lux"] = value
    for lamp in online(snapshot, 3, 4):
        if type(lamp["state"].get("power")) is not bool:
            raise ValueError("unknown original lamp state")
        lamp["state"]["power"] = before
    return snapshot
