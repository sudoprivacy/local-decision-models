"""Audit already-captured office power traces. No model, network or device I/O."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def route(steps):
    """Classify calls by observed roles, without matching user text or the verdict."""
    if not steps or any(not isinstance(step, list) or len(step) < 2 for step in steps):
        raise ValueError("Missing trace step")
    roles = [step[0] for step in steps]
    if "purpose" not in roles:
        raise ValueError("No request purpose captured")
    purpose = steps[roles.index("purpose")][1]
    if purpose != "operate":
        if "member" in roles or "partition" in roles:
            raise ValueError("Check inconsistent request purpose and group trace")
        return "other_purpose"
    # A forecast runs the old member review *before* selecting any single
    # device. Both routes can contain member + partition + a direction vote.
    early = [i for i, step in enumerate(steps)
             if step[:2] == ["default", [False, "group", "lamp"]]]
    if early:
        if len(early) != 1 or not roles.index("purpose") < early[0]:
            raise ValueError("Unexpected forecast order")
        if "member" not in roles or roles.index("member") <= early[0] or "single" in roles[:roles.index("member")]:
            raise ValueError("Forecast did not start with membership")
        if "partition" not in roles:
            return "early_members_only"
    if "partition" not in roles:
        return "no_group_review"
    if "member" in roles:
        if roles.index("member") > roles.index("partition"):
            raise ValueError("Unexpected order of the two reviews")
        return "early_members_then_group" if early else "single_then_group"
    return "direct_group"


def summarize(rows):
    """Check the full fixed suite, then measure its 100 uniform power commands."""
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        if type(row.get("mode")) is not bool:
            raise ValueError("Unspecified comparison arm")
        if not row["mode"]:
            continue
        ix = row["ix"]
        if type(ix) is not int or ix in seen:
            raise ValueError("Invalid or repeated index")
        seen.add(ix)
        expected = row["expected"]
        if expected == "stay":
            continue
        if expected not in ("turn_on", "turn_off"):
            raise ValueError("Unexpected power direction")
        ms = row["wall"]
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
            raise ValueError("Missing HTTP duration")
        if type(row["target"]) is not bool or type(row["write"]) is not bool:
            raise ValueError("Expected membership and action checks")
        correct = row["op"] == expected and row["target"]
        if correct is not row["exact"] or (correct and not row["write"]):
            raise ValueError("Inconsistent verdict")
        groups[route(row["trace"])].append((ms, correct, row["write"]))
    if seen != set(range(192)) or sum(map(len, groups.values())) != 100:
        raise ValueError("Incomplete or unexpected benchmark")

    def metrics(items):
        times = sorted(ms for ms, _, _ in items)
        return dict(requests=len(times), correct=sum(ok for _, ok, _ in items),
                    wrong_action=sum(write and not ok for _, ok, write in items),
                    over_2s=sum(ms > 2000 for ms in times), median_ms=round(statistics.median(times), 2),
                    p95_ms=times[math.ceil(len(times) * 0.95) - 1])

    result = {name: metrics(rows) for name, rows in groups.items()}
    result["all"] = metrics([item for items in groups.values() for item in items])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    with parser.parse_args().trace.open(encoding="utf8") as stream:
        print(json.dumps(summarize(map(json.loads, stream)), sort_keys=True))
