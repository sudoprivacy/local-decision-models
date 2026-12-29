"""Offline four-way comparison of actions and preserved targets.

Each group asks for either object alone, both objects, or neither. Outcomes
are evaluated on full advice. No text, names, scores or plans are exported.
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
from home_base_review import _four_results, _withdrawal_group

FORMS = ("only_second", "only_first", "both", "neither")
STAGES = ("draft", "review", "final")


def _cases(bundle, spec):
    if type(spec) is not dict or set(spec) != {"bundle", "quartets", "controls"}:
        raise ValueError("invalid_quartet_design")
    groups, extras = spec["quartets"], spec["controls"]
    if type(groups) is not list or not groups or type(extras) is not list:
        raise ValueError("invalid_quartet_design")
    rooms, held, batches = _read(bundle, spec["bundle"], lamp_groups=True, turn_review=True)
    _split(rooms, held, test=True, interface=audit.turn)
    goals = []
    for row, batch in zip(held, batches, strict=True):
        room, text = rooms[row["room"]], row["text"]
        if row.get("metric", "exact") != "exact" or audit.turn.questions(room, text) != batch:
            raise ValueError("exact_bound_cases_required")
        goals.append(audit.groups.resolve(room, text, row["labels"]))
    if any(type(ids) is not list or len(ids) != 4 for ids in groups):
        raise ValueError("invalid_quartet")
    indices = [idx for ids in groups for idx in ids] + extras
    if any(type(i) is not int for i in indices) or sorted(indices) != list(range(len(held))):
        raise ValueError("incomplete_or_repeated_indices")
    for ids in groups:
        if len({held[i]["room"] for i in ids}) != 1 or not _withdrawal_group(ids, held, batches, goals):
            raise ValueError("mismatched_targets_or_actions")
    forms = {idx: form for ids in groups for idx, form in zip(ids, FORMS, strict=True)}
    return rooms, held, batches, goals, forms


def _record_votes(counts, labels, row):
    route, first, second, review = (item[0] for item in row["votes"])
    correct_actions = [first, second] == labels[1:]
    counts["n"] += 1
    counts["route_correct"] += route == labels[0]
    counts["review_correct"] += review == audit.turn.category(labels[0])
    if labels[0] != "stop":
        # For neither, stopping the request does not require per-object votes.
        counts["objects_correct"] += correct_actions
        counts["objects_right_route_wrong"] += correct_actions and route != labels[0]
        counts["route_right_objects_wrong"] += not correct_actions and route == labels[0]


def compare(bundle, spec, reference, candidate):
    rooms, held, batches, goals, forms = _cases(bundle, spec)
    counts = {stage: {} for stage in STAGES}
    outcomes = {stage: [] for stage in STAGES}
    votes = {key: {form: Counter() for form in FORMS} for key in ("reference", "candidate")}
    for i, (row, batch, goal, left, right) in enumerate(
        zip(held, batches, goals, reference[0], candidate[0], strict=True)
    ):
        args = rooms[row["room"]], row["text"], batch
        old = audit.replay(*args, left, reference[1])
        new = audit.replay(*args, right, candidate[1])
        if i in forms:
            for key, result in (("reference", left), ("candidate", right)):
                _record_votes(votes[key][forms[i]], row["labels"], result)
        section = "grouped" if i in forms else "controls"
        for stage, a, b in zip(STAGES, old, new, strict=True):
            pair = (_outcome(goal, a, "exact"), _outcome(goal, b, "exact"))
            outcomes[stage].append(pair)
            bucket = counts[stage].setdefault(section, Counter())
            audit._count(bucket, goal, "exact", *pair)
            for key, decision in (("reference", a), ("candidate", b)):
                targets = {name for name, _ in decision.steps} if decision.route == "write" else set()
                bucket[key + "_changed_preserved"] += bool(targets.intersection(goal.preserve))
    together = {s: _four_results(spec["quartets"], results, FORMS) for s, results in outcomes.items()}
    final = counts["final"]
    holds = ["separate_regression_required"]
    for key in ("candidate_write_errors", "new_write_errors", "lost_correct_writes", "regressed"):
        if any(c[key] for c in final.values()):
            holds.append(key)
    if together["final"]["all_four"]["candidate"] != len(spec["quartets"]):
        holds.append("incomplete_quartets")
    if final.get("controls", {}).get("candidate_correct", 0) != len(spec["controls"]):
        holds.append("incomplete_controls")
    return dict(
        version="home.quartets.v1",
        trial=audit.trial.TRIAL,
        stages=counts,
        groups=together,
        votes=votes,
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
        report = compare(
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
        parser.error("Could not verify offline quartet evidence")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
