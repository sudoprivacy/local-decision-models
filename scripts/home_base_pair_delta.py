"""Measure two changes of meaning against two frozen 9B adapters, offline.

One member requests two actions. The other withdraws one or both goals,
reports a state or defers execution. Score only immediate goals here. A
non-write alone says nothing about the quality of a reply or a schedule.
"""

from __future__ import annotations

from collections import Counter

from home_base_counted_pair import questions
from home_base_grade import _paired
from home_base_scope_prompt_replay import checked_decision

ARM = "level_counts"


def _grade(decision, goals, names):
    if decision.route != "write":
        return "other_miss" if goals else "pass"
    if not goals:
        return "unexpected_write"
    actual = dict(decision.steps)
    if any(goals.get(name) != op for name, op in decision.steps):
        return "wrong_plan"
    if actual != goals:
        return "partial_write"
    if set(decision.preserve) != names - goals.keys():
        return "wrong_plan"
    return "exact"


def _member(room, text, goals, old, new):
    rows = questions(room, text, arm=ARM)
    choices = {q["state"]["指定对象"]: q["codes"] for q in rows[1:-1]}
    if type(goals) is not dict or any(
        name not in choices
        or type(op) is not str
        or op not in choices[name]
        or not (op in ("on", "off") or op.startswith("brightness:"))
        for name, op in goals.items()
    ):
        raise ValueError("invalid_pair_goals")
    names = set(choices)
    grades = [_grade(checked_decision(room, text, ARM, t), goals, names) for t in (old, new)]
    return names, grades


def compare(pairs):
    """Consume (room, full, contrast) triples, each side (text, goals, old, new).

    Both texts must name the same two lamps in the same room. A contrast
    may remove goals but may not substitute a different value or target.
    Never return inputs, predictions, device names or executable proposals.
    """
    changes, same_pair = Counter(), Counter()
    by_size = [Counter() for _ in range(3)]
    seen = set()
    good = {"pass", "exact"}
    for room, full, contrast in pairs:
        names, before = _member(room, *full)
        others, after = _member(room, *contrast)
        if names != others or len(full[1]) != 2 or not contrast[1].items() < full[1].items():
            raise ValueError("not_a_paired_contrast")
        for member, grades in ((full, before), (contrast, after)):
            key = (room, member[0])
            if key in seen:
                raise ValueError("duplicate_pair_member")
            seen.add(key)
            _paired(changes, *grades)
            for counts in (changes, by_size[len(member[1])]):
                for label, grade in zip(("prior", "candidate"), grades, strict=True):
                    counts[label + "_" + grade] += 1
                    counts[label + "_matched"] += grade in good
        old, new = (a in good and b in good for a, b in zip(before, after, strict=True))
        same_pair["n"] += 1
        same_pair["prior"] += old
        same_pair["candidate"] += new
        same_pair["lost"] += old and not new
        same_pair["gained"] += new and not old
    if not seen:
        raise ValueError("empty_pair_audit")
    return {"members": dict(changes), "by_goal_count": [dict(c) for c in by_size], "pairs": dict(same_pair)}
