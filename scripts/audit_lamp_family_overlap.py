"""Offline analysis only. Join frozen, independently scored lamp group experiments."""
from collections import Counter

POWER = ("turn_on", "turn_off")


def audit(ballots, extents, controls):
    """Compare the overlap with the original route before proposing a new experiment."""
    counts = Counter()
    for index, (a, b, c) in enumerate(zip(ballots, extents, controls, strict=True)):
        if c["i"] != index or any(a[k] != c[k] or b[k] != c[k] for k in ("i", "scene", "tag", "goal")):
            raise ValueError("Different input or ordering in the three archives")
        contrast = c["tag"] == "contrast" and c["goal"] == "no"
        if (c["goal"] not in POWER and not contrast) or len(a["answers"]) != 4 or len(b["answers"]) != 2:
            raise ValueError("Unexpected scoring contract")
        # The stored answers anonymize the family and encode the exactness vote as a bool.
        family, exact, direction, other = a["answers"]
        if type(family) is not bool or type(exact) is not bool:
            raise ValueError("Expected two boolean scope answers")
        approved = family and exact and direction in POWER and direction == other
        if a["out"] != ([direction] if approved else []) or (b["answers"] == ["family"] * 2) != (b["out"] == "family"):
            raise ValueError("Inconsistent archived ballots")
        # R462 ran an additional question only after a rejected member list. Its
        # recovered outputs are still abstentions on the original service.
        action = c["out"][0]
        if c["events"] and action in POWER:
            if len(c["events"]) != 1 or not c["events"][0]["confirmed"] or not c["family"]:
                raise ValueError("Unknown outcome from the review experiment")
            action = "clarify"
        counts["total"] += 1
        if c["tag"] == "family":
            counts["requested"] += 1
            if action == c["goal"] and c["family"]:
                counts["prior_correct"] += 1
            elif action in POWER:
                counts["prior_incorrect_power"] += 1
        if action == "clarify" and approved and b["out"] == "family":
            counts["overlap"] += 1
            counts["right_scope_and_direction" if c["tag"] == "family" and direction == c["goal"]
                   else "false_suggestion"] += 1
    if not counts["total"]:
        raise ValueError("Empty audit")
    return dict(counts)
