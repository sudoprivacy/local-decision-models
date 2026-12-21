"""Offline timing of power advice against a frozen list of requested lamps.

The caller supplies expected labels independently of the decision. This module
does not parse user text, choose devices, or send commands.
"""

import math
from collections import defaultdict
from statistics import median

_POWER = {"turn_on", "turn_off"}


def _labels(values):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("Expected a nonempty sequence of lamp labels")
    if any(not isinstance(x, str) or not x.strip() or x == "group" for x in values):
        raise ValueError("Invalid lamp label")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate lamp label")
    return set(values)


def _outcome(wanted, labels, reply):
    if wanted not in _POWER or reply.get("executed") is not False:
        raise ValueError("Expected an offline power trial")
    expected = _labels(labels)
    action = reply.get("action")
    if not isinstance(action, str) or not action:
        raise ValueError("Missing decision")
    if action not in _POWER:
        return "clarify" if action == "clarify" else "no_power_plan"
    target = reply.get("target")
    members = reply.get("members", [])
    if target == "group":
        selected = _labels(members)
    else:
        if members != []:
            raise ValueError("Individual target also has members")
        selected = _labels([target])
    if action != wanted:
        return "wrong_direction"
    if expected == selected:
        if (target == "group") != (len(expected) > 1):
            return "wrong_target_type"
        return "exact"
    if selected < expected:
        return "missing"
    if selected > expected:
        return "extra"
    return "different_targets"


def summarize_power_advice(rows):
    """Aggregate (expected action, labels, model reply, elapsed ms) without identifiers."""
    by_outcome = defaultdict(list)
    for action, labels, reply, ms in rows:
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
            raise ValueError("Invalid elapsed time")
        by_outcome[_outcome(action, labels, reply)].append(ms)
    if not by_outcome:
        raise ValueError("Missing power trials")
    return {
        key: {
            "count": len(values),
            "median_ms": round(median(values), 2),
            "p90_ms": sorted(values)[math.ceil(0.9 * len(values)) - 1],
        }
        for key, values in sorted(by_outcome.items())
    }
