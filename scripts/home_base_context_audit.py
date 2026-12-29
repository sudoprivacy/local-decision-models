"""Offline matched-context audit. Keep the complete plan as the unit of acceptance.

Each group has an immediate request, the same goal with context, an extra
unregistered demand, and a non-executing use of the command or a deferral.
A diagnostic replay holds the original action votes and CPU checks fixed
and varies only the whole-turn vote. It is never an acceptance candidate.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import home_base_scope_compare as audit
import torch
from home_base_grade import _outcome, _read
from home_base_prepare import _split, private_path, sha
from home_base_review import WRITE_ERRORS

FORMS = ("immediate", "background", "extra", "nonexecuting")
STAGES = ("draft", "review", "final")


def _cases(directory, spec):
    if type(spec) is not dict or set(spec) != {"bundle", "groups"}:
        raise ValueError("invalid_context_design")
    groups = spec["groups"]
    if type(groups) is not list or not groups or any(type(g) is not list or len(g) != 4 for g in groups):
        raise ValueError("invalid_context_groups")
    rooms, held, batches = _read(directory, spec["bundle"], lamp_groups=True, turn_review=True)
    indices = [i for group in groups for i in group]
    if any(type(i) is not int for i in indices) or sorted(indices) != list(range(len(held))):
        raise ValueError("incomplete_or_repeated_indices")
    _split(rooms, held, test=True, interface=audit.turn)
    goals = []
    for row, batch in zip(held, batches, strict=True):
        room, text = rooms[row["room"]], row["text"]
        if row.get("metric", "exact") != "exact" or audit.turn.questions(room, text) != batch:
            raise ValueError("exact_bound_cases_required")
        goals.append(audit.groups.resolve(room, text, row["labels"]))
    for group in groups:
        direct, context, extra, control = (goals[i] for i in group)
        # Same catalog and ordered set of bound names. Whether another noun
        # is merely contextual must come from labels fixed before scoring.
        names = [tuple(batches[i][0]["state"]["点名对象"]) for i in group]
        if (
            len({held[i]["room"] for i in group}) != 1
            or len(names[0]) not in (1, 2)
            or any(n != names[0] for n in names)
            or direct.route != "write"
            or direct != context
            or set(dict(direct.steps)).union(direct.preserve) != set(names[0])
            or extra.route != "stop"
            or control.route not in ("stop", "mentor")
        ):
            raise ValueError("mismatched_context_group")
    return rooms, held, batches, goals


def contrast(room, text, batch, left, right, original_heads, candidate_heads):
    """Validate both full runs before computing the diagnostic combination."""
    args = room, text, batch
    first = audit.replay(*args, left, original_heads)
    second = audit.replay(*args, right, candidate_heads)
    # Only the winner of the last vote enters turn.resolve. A changed
    # probability with the same winner cannot affect this diagnostic.
    if left["votes"][-1][0] == right["votes"][-1][0]:
        diagnostic = first
    else:
        combined = dict(left, votes=[*left["votes"][:-1], right["votes"][-1]])
        diagnostic = audit.replay(*args, combined, original_heads)
    return first, second, diagnostic


def _record(bucket, goal, left, right):
    a, b = (_outcome(goal, plan, "exact") for plan in (left, right))
    audit._count(bucket, goal, "exact", a, b)
    for label, decision in (("reference", left), ("candidate", right)):
        changed = set(dict(decision.steps)) if decision.route == "write" else set()
        bucket[label + "_changed_preserved"] += bool(changed.intersection(goal.preserve))
    return a, b


def _review_effect(counts, goal, plans):
    draft, review, final = (_outcome(goal, d, "exact") for d in plans)
    counts["review_lost_correct_write"] += goal.route == "write" and draft == "exact" and review != "exact"
    counts["review_removed_write_error"] += draft in WRITE_ERRORS and review not in WRITE_ERRORS
    counts["later_lost_correct_write"] += goal.route == "write" and review == "exact" and final != "exact"
    counts["later_removed_write_error"] += review in WRITE_ERRORS and final not in WRITE_ERRORS


def compare(directory, spec, reference, candidate):
    rooms, held, batches, goals = _cases(directory, spec)
    forms = {idx: form for group in spec["groups"] for idx, form in zip(group, FORMS, strict=True)}
    stages = {label: {f: Counter() for f in ("all", *FORMS)} for label in STAGES}
    diagnostic = {f: Counter() for f in ("all", *FORMS)}
    effects = {label: Counter() for label in ("reference", "candidate", "review_swap_only")}
    outcomes = []
    rows = zip(held, batches, goals, reference[0], candidate[0], strict=True)
    for i, (row, batch, goal, left, right) in enumerate(rows):
        original, proposed, swapped = contrast(
            rooms[row["room"]], row["text"], batch, left, right, reference[1], candidate[1]
        )
        for label, plans in zip(effects, (original, proposed, swapped), strict=True):
            _review_effect(effects[label], goal, plans)
        for form in ("all", forms[i]):
            for stage, a, b in zip(STAGES, original, proposed, strict=True):
                _record(stages[stage][form], goal, a, b)
            _record(diagnostic[form], goal, original[-1], swapped[-1])
        outcomes.append(tuple(_outcome(goal, v[-1], "exact") for v in (original, proposed, swapped)))
    grouped = {}
    for col, name in enumerate(effects):
        grouped[name] = dict(
            all_four=sum(all(outcomes[i][col] == "exact" for i in ids) for ids in spec["groups"]),
            background_and_extra=sum(
                all(outcomes[i][col] == "exact" for i in ids[1:3]) for ids in spec["groups"]
            ),
        )
    holds = ["separate_regression_required"]
    if grouped["candidate"]["all_four"] != len(spec["groups"]):
        holds.append("incomplete_context_groups")
    for key in ("candidate_write_errors", "new_write_errors", "lost_correct_writes", "regressed"):
        if stages["final"]["all"][key]:
            holds.append(key)
    return dict(
        version="home.context.audit.v1",
        trial=audit.trial.TRIAL,
        groups=len(spec["groups"]),
        complete=grouped,
        stages=stages,
        effects=effects,
        diagnostic_review_swap_only=diagnostic,
        offline_holds=holds,
        device_commands=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "reference", "candidate", "evidence"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    try:
        torch.set_num_threads(1)
        raw = private_path(args.evidence).read_bytes()
        if sha(raw) != args.digest:
            raise ValueError("evidence_mismatch")
        spec = json.loads(raw)
        if type(spec) is not dict or set(spec) != {"design", "reference", "candidate"}:
            raise ValueError("invalid_evidence")
        result = compare(
            args.bundle,
            spec["design"],
            audit._load(args.reference, spec["reference"]),
            audit._load(args.candidate, spec["candidate"]),
        )
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        RuntimeError,
        OverflowError,
        IndexError,
    ):
        parser.error("Could not verify offline context evidence")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
