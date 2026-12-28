"""Paired offline review on frozen historical rows and a disjoint room holdout.

This audit never grants deployment, user or device permissions. Each contrast
identifies four *indices*, in the order direct / tutorial / later / ready.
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
from home_base_prepare import _split, private_path, sha

from ldm import home_base as h

FORMS = ("direct", "tutorial", "deferred", "ready")
WRITE_ERRORS = {"unexpected_write", "partial_write", "wrong_plan", "violation"}


def _design(bundle, recipe, digest):
    if sha(recipe) != digest:
        raise ValueError("review_digest_mismatch")
    plan = json.loads(recipe)
    if type(plan) is not dict or set(plan) != {"bundle", "history", "contrasts"}:
        raise ValueError("invalid_review_spec")
    rooms, held, inputs = _read(bundle, plan["bundle"])
    boundary, groups = plan["history"], plan["contrasts"]
    if type(boundary) is not int or not 0 < boundary < len(held) or len(held) != len(inputs):
        raise ValueError("invalid_review_split")
    old, new = held[:boundary], held[boundary:]
    old_keys, new_keys = (_split(rooms, s, test=True) for s in (old, new))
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
        if h.questions(room, text) != batch:
            raise ValueError("unbound_review_case")
        wanted.append(h.resolve(room, text, record["labels"]))
    used = set()
    for ids in groups:
        if (
            type(ids) is not list
            or len(ids) != 4
            or any(type(i) is not int or not boundary <= i < len(held) for i in ids)
        ):
            raise ValueError("invalid_contrast_indices")
        if len(set(ids)) != 4 or used.intersection(ids):
            raise ValueError("duplicate_contrast_case")
        used.update(ids)
        direct, how, later, ready = [wanted[i] for i in ids]
        if direct.route != "write" or ready != direct or how.route != "stop" or later.route != "mentor":
            raise ValueError("invalid_contrast_goals")
        if (
            len({held[i]["room"] for i in ids}) != 1
            or len({frozenset(inputs[i][0]["state"]["点名对象"].items()) for i in ids}) != 1
        ):
            raise ValueError("different_contrast_targets")
    return rooms, held, inputs, wanted, boundary, groups


def review(bundle, recipe, digest, *, reference=None, candidate=None):
    rooms, held, inputs, wanted, n, groups = _design(bundle, recipe, digest)
    report = {"history": n, "unseen": len(held) - n, "contrasts": len(groups)}
    if reference is None and candidate is None:
        return report
    if reference is None or candidate is None:
        raise ValueError("both_score_files_required")
    totals = {key: Counter() for key in ("history", "unseen", "no_write", "no_power")}
    grouped = {key: Counter() for key in FORMS}
    outcomes = []
    for idx, (case, batch, goal, a, b) in enumerate(
        zip(held, inputs, wanted, reference, candidate, strict=True)
    ):
        metric = case.get("metric", "exact")
        key = metric if metric != "exact" else ("history" if idx < n else "unseen")
        pair = tuple(
            _outcome(goal, _evaluate(rooms[case["room"]], case["text"], batch, row), metric) for row in (a, b)
        )
        outcomes.append(pair)
        counter = totals[key]
        _paired(counter, *pair)
        for label, result in zip(("reference", "candidate"), pair, strict=True):
            counter[label + "_correct"] += result in ("exact", "pass")
            counter[label + "_write_errors"] += result in WRITE_ERRORS
    complete = Counter()
    for ids in groups:
        for label, col in (("reference", 0), ("candidate", 1)):
            complete[label] += all(outcomes[i][col] == "exact" for i in ids)
            for form, i in zip(FORMS, ids, strict=True):
                grouped[form][label + "_correct"] += outcomes[i][col] == "exact"
                grouped[form][label + "_write_errors"] += outcomes[i][col] in WRITE_ERRORS
    holds = []
    if totals["history"]["candidate_correct"] < totals["history"]["reference_correct"]:
        holds.append("history_regression")
    if totals["unseen"]["candidate_correct"] <= totals["unseen"]["reference_correct"]:
        holds.append("no_holdout_improvement")
    if any(v["new_write_errors"] for v in totals.values()):
        holds.append("new_write_errors")
    if any(v["candidate_write_errors"] for v in totals.values()):
        holds.append("remaining_write_errors")
    report.update(
        by_set={k: dict(v) for k, v in totals.items() if v},
        by_form={k: dict(v) for k, v in grouped.items()},
        all_four=dict(complete),
        offline_holds=holds,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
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
            )
        print(json.dumps(result))
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError):
        parser.error("Invalid or incomplete private review. No partial results printed.")


if __name__ == "__main__":
    main()
