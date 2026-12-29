"""Paired offline review on frozen historical rows and a disjoint room holdout.

This audit never grants deployment, user or device permissions. Each contrast
identifies four indices in the order direct / tutorial / later / ready.
Alternatively, use tagged pairs of an immediate command and a contrast.
Withdrawal quartets keep both targets in order, varying only which requests
remain active. An abstention is correct only in the cancel-both member.
The case author reviews the language. The code checks the data, labels, room,
endpoints and resulting actions, not the meaning of free text.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from home_base_grade import _evaluate, _outcome, _paired, _read
from home_base_prepare import _interface, _split, private_path, sha

FORMS = ("direct", "tutorial", "deferred", "ready")
WITHDRAWALS = ("withdraw_first", "withdraw_second", "do_both", "withdraw_both")
PAIR_ROUTES = {
    "more": "stop",
    "extra": "stop",
    "room": "stop",
    "question": "stop",
    "event": "mentor",
    "cancel": "stop",
    "timer": "mentor",
    "quote": "stop",
    "translation": "stop",
    "unspecified": "stop",
    "complex": "mentor",
    "query": "read",
}
WRITE_ERRORS = {"unexpected_write", "partial_write", "wrong_plan", "violation"}
LAMP_PAIRS = ("single", "value", "double", "repeat")


def _lamp_pair(kind, first, second, direct, contrast):
    """Both requests specify the same goal but change the set of lamps."""
    if first[0] not in ("one", "pair") or not second[0].startswith("others/"):
        return False
    op = second[0].split("/", 1)[1]
    if contrast.route != "write" or any(v != op for _, v in direct.steps):
        return False
    if len(first) == 2:
        return kind == ("single" if op in ("on", "off") else "value")
    if len(first) != 3:
        return False
    if kind == "double":
        return len(direct.steps) == len(contrast.preserve) == 2
    return (
        kind == "repeat"
        and len(direct.steps) == len(contrast.preserve) == 1
        and direct.preserve == contrast.preserve
        and set(direct.steps) < set(contrast.steps)
    )


def _withdrawal_group(ids, held, inputs, wanted):
    labels = [held[i]["labels"] for i in ids]
    objects = [tuple(inputs[i][0]["state"]["点名对象"]) for i in ids]
    if len(set(objects)) != 1 or len(objects[0]) != 2:
        return False
    first, second = objects[0]
    both = wanted[ids[2]]
    if both.route != "write" or tuple(n for n, _ in both.steps) != (first, second):
        return False
    (_, a), (_, b) = both.steps
    return labels == [
        ["one", "preserve", b],
        ["one", a, "preserve"],
        ["pair", a, b],
        ["stop", "stop", "stop"],
    ]


def _design(bundle, recipe, digest, *, lamp_groups=False, turn_review=False):
    if sha(recipe) != digest:
        raise ValueError("review_digest_mismatch")
    plan = json.loads(recipe)
    if type(plan) is not dict or set(plan) not in (
        {"bundle", "history", "contrasts"},
        {"bundle", "history", "pairs"},
        {"bundle", "history", "withdrawals"},
    ):
        raise ValueError("invalid_review_spec")
    rooms, held, inputs = _read(bundle, plan["bundle"], lamp_groups=lamp_groups, turn_review=turn_review)
    interface = _interface(lamp_groups, turn_review)
    targets = _interface(lamp_groups)
    (design,) = plan.keys() - {"bundle", "history"}
    paired = design == "pairs"
    boundary, groups = plan["history"], plan[design]
    if type(boundary) is not int or not 0 < boundary < len(held) or len(held) != len(inputs):
        raise ValueError("invalid_review_split")
    old, new = held[:boundary], held[boundary:]
    old_keys, new_keys = (_split(rooms, s, test=True, interface=interface) for s in (old, new))
    if any(a & b for a, b in zip(old_keys, new_keys, strict=True)):
        raise ValueError("overlapping_holdout")
    if not any(c.get("metric", "exact") == "exact" for c in old) or any(
        c.get("metric", "exact") != "exact" for c in new
    ):
        raise ValueError("exact_holdout_required")
    if type(groups) is not list or not groups:
        raise ValueError("empty_contrasts")
    wanted = []
    for record, batch in zip(held, inputs, strict=True):
        room, text = rooms[record["room"]], record["text"]
        if interface.questions(room, text) != batch:
            raise ValueError("unbound_review_case")
        wanted.append(targets.resolve(room, text, record["labels"]))
    used = set()
    for row in groups:
        if type(row) is not list or len(row) != (3 if paired else 4):
            raise ValueError("invalid_contrast_indices")
        ids = row[1:] if paired else row
        if any(type(i) is not int or not boundary <= i < len(held) for i in ids):
            raise ValueError("invalid_contrast_indices")
        if len(set(ids)) != len(ids) or used.intersection(ids):
            raise ValueError("duplicate_contrast_case")
        used.update(ids)
        direct, contrast, *rest = [wanted[i] for i in ids]
        if design == "withdrawals":
            valid = _withdrawal_group(ids, held, inputs, wanted)
        elif paired and lamp_groups and row[0] in LAMP_PAIRS:
            first, second = (held[i]["labels"] for i in ids)
            valid = _lamp_pair(row[0], first, second, direct, contrast)
        elif paired:
            valid = type(row[0]) is str and PAIR_ROUTES.get(row[0]) == contrast.route
        else:
            later, ready = rest
            valid = ready == direct and contrast.route == "stop" and later.route == "mentor"
        if direct.route != "write" or not valid:
            raise ValueError("invalid_contrast_goals")
        if (
            len({held[i]["room"] for i in ids}) != 1
            or len({frozenset(inputs[i][0]["state"]["点名对象"].items()) for i in ids}) != 1
        ):
            raise ValueError("different_contrast_targets")
    return rooms, held, inputs, wanted, boundary, groups, design


def _pair_results(groups, outcomes):
    counts = {key: Counter() for key in (*PAIR_ROUTES, *LAMP_PAIRS, "all")}
    for kind, yes, no in groups:
        for group in (kind, "all"):
            counter = counts[group]
            counter["n"] += 1
            for j, label in enumerate(("reference", "candidate")):
                direct, contrast = outcomes[yes][j], outcomes[no][j]
                counter[label + "_direct"] += direct == "exact"
                counter[label + "_contrast"] += contrast == "exact"
                counter[label + "_both"] += direct == contrast == "exact"
                counter[label + "_write_errors"] += (direct in WRITE_ERRORS) + (contrast in WRITE_ERRORS)
    return {key: dict(count) for key, count in counts.items() if count}


def _four_results(groups, outcomes, forms):
    grouped = {key: Counter() for key in forms}
    complete = Counter()
    for ids in groups:
        for label, col in (("reference", 0), ("candidate", 1)):
            complete[label] += all(outcomes[i][col] == "exact" for i in ids)
            for form, i in zip(forms, ids, strict=True):
                grouped[form][label + "_correct"] += outcomes[i][col] == "exact"
                grouped[form][label + "_write_errors"] += outcomes[i][col] in WRITE_ERRORS
    return {"by_form": {k: dict(v) for k, v in grouped.items()}, "all_four": dict(complete)}


def _partial_votes(counts, goal, answer, row, cancelled, turn_review):
    """Explain missing actions independently of the final decision. These counts overlap."""
    ((name, operation),) = goal.steps
    route, *votes = (choice for choice, _ in row["votes"])
    if turn_review:
        counts["review_named_now"] += votes.pop() == "named_now"
    counts["n"] += 1
    counts["intent_one"] += route == "one"
    counts["cancelled_preserved"] += votes[cancelled] == "preserve"
    counts["remaining_action_correct"] += votes[1 - cancelled] == operation
    counts["withheld"] += answer.route != "write"
    steps = dict(answer.steps) if answer.route == "write" else {}
    counts["changed_cancelled"] += goal.preserve[0] in steps
    counts["omitted_remaining"] += answer.route == "write" and name not in steps
    counts["altered_remaining"] += name in steps and steps[name] != operation


def review(bundle, recipe, digest, *, reference=None, candidate=None, lamp_groups=False, turn_review=False):
    rooms, held, inputs, wanted, n, groups, design = _design(
        bundle, recipe, digest, lamp_groups=lamp_groups, turn_review=turn_review
    )
    interface = _interface(lamp_groups, turn_review)
    report = {"history": n, "unseen": len(held) - n, design: len(groups)}
    if reference is None and candidate is None:
        return report
    if reference is None or candidate is None:
        raise ValueError("both_score_files_required")
    totals = {key: Counter() for key in ("history", "unseen", "no_write", "no_power")}
    withdrawn = (
        {i: pos for group in groups for pos, i in enumerate(group[:2])} if design == "withdrawals" else {}
    )
    partial = {"reference": Counter(), "candidate": Counter()}
    outcomes = []
    for idx, (case, batch, goal, a, b) in enumerate(
        zip(held, inputs, wanted, reference, candidate, strict=True)
    ):
        metric = case.get("metric", "exact")
        key = metric if metric != "exact" else ("history" if idx < n else "unseen")
        answers = tuple(
            _evaluate(rooms[case["room"]], case["text"], batch, row, interface=interface) for row in (a, b)
        )
        if idx in withdrawn:
            for counts, answer, row in zip(partial.values(), answers, (a, b), strict=True):
                _partial_votes(counts, goal, answer, row, withdrawn[idx], turn_review)
        pair = tuple(_outcome(goal, answer, metric) for answer in answers)
        outcomes.append(pair)
        counter = totals[key]
        _paired(counter, *pair)
        if design == "withdrawals" and goal.route == "write":
            counter["lost_correct_writes"] += pair[0] == "exact" and pair[1] != "exact"
            counter["gained_correct_writes"] += pair[1] == "exact" and pair[0] != "exact"
        for label, result in zip(("reference", "candidate"), pair, strict=True):
            counter[label + "_correct"] += result in ("exact", "pass")
            counter[label + "_write_errors"] += result in WRITE_ERRORS
    holds = []
    if totals["history"]["candidate_correct"] < totals["history"]["reference_correct"]:
        holds.append("history_regression")
    if totals["unseen"]["candidate_correct"] <= totals["unseen"]["reference_correct"]:
        holds.append("no_holdout_improvement")
    if any(v["new_write_errors"] for v in totals.values()):
        holds.append("new_write_errors")
    if any(v["candidate_write_errors"] for v in totals.values()):
        holds.append("remaining_write_errors")
    report.update(by_set={k: dict(v) for k, v in totals.items() if v}, offline_holds=holds)
    if design == "pairs":
        report["by_pair"] = _pair_results(groups, outcomes)
    else:
        forms = WITHDRAWALS if design == "withdrawals" else FORMS
        report.update(_four_results(groups, outcomes, forms))
        if design == "withdrawals":
            report["partial_votes"] = {k: dict(v) for k, v in partial.items()}
            if any(v["lost_correct_writes"] for v in totals.values()):
                holds.append("lost_correct_writes")
            if report["all_four"]["candidate"] < len(groups):
                holds.append("incomplete_withdrawals")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--lamp-groups", action="store_true")
    parser.add_argument("--turn-review", action="store_true")
    a = parser.parse_args()
    try:
        with ExitStack() as stack:

            def scores(path):
                if path is None:
                    return None
                return map(json.loads, stack.enter_context(private_path(path).open(encoding="utf8")))

            result = review(
                a.bundle,
                private_path(a.review).read_bytes(),
                a.digest,
                reference=scores(a.reference),
                candidate=scores(a.candidate),
                lamp_groups=a.lamp_groups,
                turn_review=a.turn_review,
            )
        print(json.dumps(result))
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError):
        parser.error("Invalid or incomplete private review. No partial results printed.")


if __name__ == "__main__":
    main()
