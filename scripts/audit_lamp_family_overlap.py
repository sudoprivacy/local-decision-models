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


def reviewed_extent_breakdown(ballots, extents, controls):
    """Separate possible scope errors *after* the archived route's final checks.

    A stand-alone vote can agree on a quoted command. Only count a proposal
    that passed the original intent, member and task checks in the actual trial.
    Neither category here is a grant to operate devices.
    """
    a, b, c = list(ballots), list(extents), list(controls)
    audit(a, b, c)
    counts = Counter()
    for ballot, extent, control in zip(a, b, c, strict=True):
        if not control["events"]:
            continue
        counts["reviewed"] += 1
        op, members, target = control["out"]
        if op not in POWER:
            counts["abstained"] += 1
            continue
        event, = control["events"]
        if (event.get("confirmed") is not True or target != "group" or len(set(members)) != len(members)
                or len(members) < 2 or ballot["out"] != [op]
                or any(event.get(k) != op for k in ("direction", "before", "power"))):
            raise ValueError("Cannot establish which proposal survived the reviews")
        votes = extent["answers"]
        if any(v not in ("family", "none", "trio", "all", "others") for v in votes):
            raise ValueError("Unrecognized archived inventory answer")
        if votes == ["family", "family"]:
            scope = "both"
        elif "family" in votes and "none" in votes:
            scope = "one_abstention"
        elif votes == ["none", "none"]:
            scope = "two_abstentions"
        else:
            scope = "competing_extent"
        correct = control["tag"] == "family" and op == control["goal"]
        counts[scope + ("_correct" if correct else "_wrong")] += 1
    return dict(counts)
