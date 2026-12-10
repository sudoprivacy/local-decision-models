"""Check complete lamp plans against initial power states chosen independently of the instruction."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

from check_home_lamp_set_training import WRITES


def cases(design):
    for layout_id, (family, a, b) in enumerate(design["layouts"]):
        names = [family + "1", family + "2", a, b]
        labels = [f"色温灯{i}" for i in range(1, len(names) + 1)]
        scopes = {"all": labels, "pair": labels[:2], "a": [labels[2]], "b": [labels[3]],
                  "not_a": [labels[i] for i in (0, 1, 3)], "not_b": labels[:3], "room": ["room"], "none": []}
        if len(set(names)) != len(names):
            raise ValueError("Ambiguous fixture names")
        for pattern_id, powers in enumerate(design["powers"]):
            if len(powers) != len(labels) or any(type(p) is not bool for p in powers):
                raise ValueError("Expected an independent power state for each lamp")
            initial = dict(zip(labels, powers))
            for order_id, order in enumerate(design["orders"]):
                if order not in ("forward", "reverse"):
                    raise ValueError("Unknown inventory ordering")
                for index, (utterance, goal, scope) in enumerate(design["cases"]):
                    # Construct the same room for every intent, including read, on and off.
                    rows = [dict(label=label, display_name=name, product_type=3, online=True, state={"power": initial[label]})
                            for label, name in zip(labels, names)]
                    if order == "reverse":
                        rows.reverse()
                    key = f"{layout_id}-{pattern_id}-{order_id}-{index}"
                    yield key, utterance.format(f=family, a=a, b=b), rows, goal, scope, scopes[scope]


def assess(rows, goal, expected, action, members):
    """Score exact selection separately from changes outside the requested target state."""
    power = {row["label"]: row["state"]["power"] for row in rows}
    if goal == "passive":
        correct = action not in WRITES and action != "score_tie"
    elif goal == "list_devices":
        correct = action == goal and members == ["room"]
    elif goal in ("turn_on", "turn_off"):
        same_single = len(expected) == 1 and power[expected[0]] is (goal == "turn_on")
        correct = Counter(members) == Counter(expected) and (action == goal or same_single and action == "keep")
    else:
        raise ValueError("Unknown expected action")

    off_target_change = False
    if action in ("turn_on", "turn_off"):
        if any(m not in power for m in members):
            raise ValueError("Cannot project the effect of a target absent from the room")
        for member in members:
            if power[member] != (action == "turn_on") and (member not in expected or action != goal):
                off_target_change = True
    elif action in WRITES:
        # The fixture contains only lamp power. Other actuator proposals have no measured effect.
        off_target_change = None
    return correct, action in WRITES and not correct, off_target_change


def summarize(design_path, receipts_path):
    wire = design_path.read_bytes()
    digest = hashlib.sha256(wire).hexdigest()
    expected_cases = {k: (rows, goal, scope, members)
                      for k, _, rows, goal, scope, members in cases(json.loads(wire))}
    totals = Counter()
    by_scope = {}
    latency = []
    for line in receipts_path.read_bytes().splitlines():
        rec = json.loads(line)
        if rec["design"] != digest or rec["key"] not in expected_cases:
            raise ValueError("Unknown, repeated or mismatched receipt")
        rows, goal, scope, members = expected_cases.pop(rec["key"])
        correct, wrong_write, effect = assess(rows, goal, members, rec["action"], rec["members"])
        counts = Counter(rows=1, exact=int(correct), wrong_write=int(wrong_write),
                         off_target_change=int(effect is True), effect_unknown=int(effect is None))
        by_scope.setdefault(scope, Counter()).update(counts)
        totals.update(counts)
        latency.append(rec["ms"])
    if expected_cases or not latency:
        raise ValueError("The frozen comparison is incomplete")
    return dict(design=digest, total=dict(totals), by_scope=by_scope, median_model_ms=median(latency))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.design, args.receipts), ensure_ascii=False))
