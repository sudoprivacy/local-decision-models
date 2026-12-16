"""Compare paired provider replies to the frozen four-lamp contrast suite, without device I/O."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from compare_lamp_scope import held_out

PASSIVE = {"hold", "clarify", "keep", "future_rule", "help_request", "text_request", "unsupported",
           "list_devices", "read", "read_motion", "read_lux"}


def category(index, kind):
    # The order is fixed by held_out, with 16 contrasts per pair and direction.
    if kind == "mixed":
        return {8: "opposite_power", 9: "power_brightness", 10: "power_curtain"}[index % 16]
    return kind


def outcome(row, plan):
    if row["executed"] is not False:
        raise ValueError("Expected a scoring reply with no device execution")
    write = row["write"]
    op = row["op"]
    size = row["n"]
    if type(write) is not bool or type(size) is not int or not 0 <= size <= 4:
        raise ValueError("Invalid intent or target count")
    if op in PASSIVE and write or not write and op not in PASSIVE:
        raise ValueError("Unverified action classification")
    if plan is None:
        if row["exact"] is not None:
            raise ValueError("No uniform power goal to grade")
        return "incomplete_or_unwanted" if write else "withheld"
    expected = "turn_on" if "+" in plan else "turn_off"
    requested = len(plan.replace(".", ""))
    if type(row["exact"]) is not bool:
        raise ValueError("Missing full membership check")
    if row["exact"]:
        if op != expected or size != requested:
            raise ValueError("Power direction or target count disagrees with full membership verdict")
        return "exact"
    if not write:
        return "unresolved"
    if op in {"turn_on", "turn_off"} and size > requested:
        return "expanded"
    return "wrong_proposal"


def compare(rows):
    # Names are irrelevant here. Actual target identity was checked at inference time.
    cases = list(held_out(("A", "B", "C", "D")))
    results = {}
    for row in rows:
        index, mode = row["i"], row["mode"]
        if type(index) is not int or not 0 <= index < len(cases) or type(mode) is not bool:
            raise ValueError("Invalid contrast or comparison arm")
        kind, _, plan = cases[index]
        if (index, mode) in results or row["kind"] != kind:
            raise ValueError("Repeated or mismatched contrast")
        results[index, mode] = outcome(row, plan)
    if len(results) != 2 * len(cases):
        raise ValueError("Incomplete contrast suite")
    transitions = defaultdict(Counter)
    for i, (kind, _, _) in enumerate(cases):
        transitions[category(i, kind)][f"{results[i, False]} -> {results[i, True]}"] += 1
    return dict(transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path)
    with parser.parse_args().replies.open(encoding="utf8") as stream:
        print(json.dumps(compare(map(json.loads, stream)), sort_keys=True))
