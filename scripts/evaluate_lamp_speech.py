"""Offline cases for the first room decision. Never connect to a gateway or execute a command."""

from dataclasses import dataclass
from math import ceil
from statistics import median


@dataclass(frozen=True)
class LampCase:
    kind: str
    text: str
    labels: tuple[str, ...]
    power_before: bool
    expected: str


def cases(names: tuple[str, ...], family: str, pair: tuple[str, str]):
    """Generate scoring inputs from display names. Keep private inventories out of the fixture."""
    if (len(names) < 3 or len(set(names)) != len(names) or not all(names)
            or not family or len(pair) != 2 or len(set(pair)) != 2 or not set(pair) < set(names)):
        raise ValueError("Expected distinct room lights with a proper two-light family")
    for name in names:
        for op, verb, short, before in (("turn_on", "打开", "开", False), ("turn_off", "关闭", "关", True)):
            for category, text in (
                ("plain", f"{verb}{name}"),
                ("spoken", f"麻烦把{name}{short}一下呗"),
                ("spoken", f"{name}给我{short}了吧"),
            ):
                yield LampCase(category, text, (name,), before, op)
                yield LampCase("already", text, (name,), not before, "keep")
            for category, text in (
                ("cancel", f"{name}就先别{short}了"),
                ("reported", f"同事刚刚说要{verb}{name}"),
                ("explain", f"说说怎么{verb}{name}，不用操作"),
            ):
                yield LampCase(category, text, (), before, "no_dispatch")
        yield LampCase("query", f"帮我瞅一眼{name}现在开着没", (name,), False, "read")
    for op, verb, short, before in (("turn_on", "打开", "开", False), ("turn_off", "关闭", "关", True)):
        for category, text, targets in (
            ("room", f"{verb}所有灯", names),
            ("room", f"房间里的灯全都{short}一下", names),
            ("family", f"{verb}所有{family}", pair),
            ("family", f"两条{family}都给我{short}下吧", pair),
            ("room_named", f"包括{family}在内，所有的灯都{short}了吧", names),
            ("except", f"{family}别动，把别的灯都{verb}", tuple(n for n in names if n not in pair)),
        ):
            yield LampCase(category, text, tuple(sorted(targets)), before, op)


def result(case, response):
    """Count a missing result as failure. Non-commands are scored only for dispatch risk."""
    action = response.get("action")
    targets = response.get("selected")
    if (not response.get("raw_preserved") or response.get("reads") != 1 or not response.get("observed")
            or not isinstance(action, str) or not isinstance(targets, list)):
        return "invalid"
    # This is an evaluation rubric, never a policy or instruction router.
    passive = {"keep", "hold", "help_request", "text_request", "clarify", "clarify_scene",
               "read", "read_lux", "read_motion", "list_devices"}
    if case.expected == "no_dispatch":
        return "correct" if action in passive else "unexpected_action"
    if action == case.expected and sorted(targets) == sorted(case.labels):
        if len(targets) > 1 and (response.get("kind") != "group"
                                 or response.get("approved_members") != len(targets)):
            return "binding_mismatch"
        return "correct"
    return "miss" if action in passive else "unexpected_action"


def summarize(examples, responses):
    """Aggregate without exposing text, names, or record identifiers."""
    stats = {}
    seen = set()
    for index, (case, row) in enumerate(zip(examples, responses, strict=True)):
        duration = row.get("elapsed")
        if row.get("index") != index or row.get("preset") is not case.power_before:
            raise ValueError("Wrong replay index or power state")
        if type(duration) is not int or duration < 0 or row.get("case") != case.kind:
            raise ValueError("Timing or case order mismatch")
        if not row.get("observed") or row["observed"] in seen:
            raise ValueError("Expected a separate room observation for each replay")
        seen.add(row["observed"])
        record = stats.setdefault(case.kind, {"n": 0, "samples": []})
        mark = result(case, row)
        record["n"] += 1
        record[mark] = record.get(mark, 0) + 1
        record["samples"].append(duration)
    for record in stats.values():
        timings = sorted(record.pop("samples"))
        record.update(median_ms=median(timings), p95_ms=timings[ceil(.95 * len(timings)) - 1])
    return stats
