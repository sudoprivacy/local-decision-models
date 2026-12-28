"""Audit archived, ordered 9B votes. Report complete plans and false writes separately."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from home_base_prepare import _interface, catalog, private_path, sha, verify_interface

from ldm import home_base as h


def _read(bundle, digest, *, lamp_groups=False, turn_review=False):
    private_path(bundle)
    path = bundle / "manifest.json"
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError("manifest_mismatch")
    m = json.loads(raw)
    verify_interface(m, lamp_groups=lamp_groups, turn_review=turn_review)
    names = {"answers.private.json", "held.private.json", "train.jsonl"}
    if set(m["files"]) != names:
        raise ValueError("invalid_manifest")
    files = {name: (bundle / name).read_bytes() for name in names}
    if any(sha(raw) != m["files"][name] for name, raw in files.items()):
        raise ValueError("bundle_mismatch")
    data = json.loads(files["answers.private.json"])
    if not data["held"] or len(data["held"]) != m["n"]:
        raise ValueError("invalid_size")
    return catalog(data["rooms"]), data["held"], json.loads(files["held.private.json"])


def _evaluate(room, text, batch, output, *, interface=h):
    if interface.questions(room, text) != batch:
        raise ValueError("input_mismatch")
    # Same ordered request digest as the isolated DGX inference job.
    expected = sha(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode())
    if type(output) is not dict or set(output) != {"h", "votes", "ms"} or output["h"] != expected:
        raise ValueError("response_mismatch")
    ms = output["ms"]
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
        raise ValueError("invalid_time")
    votes = output["votes"]
    if type(votes) is not list or any(type(pair) is not list or len(pair) != 2 for pair in votes):
        raise ValueError("invalid_votes")
    probabilities = [p for _, p in votes]
    prediction, _ = interface.infer(room, text, lambda _: (probabilities, round(ms)))
    for row, (choice, probs) in zip(batch, votes, strict=True):
        peak = max(probs)
        winner = row["codes"][probs.index(peak)] if probs.count(peak) == 1 else None
        if choice != winner:
            raise ValueError("inconsistent_vote")
    return prediction


def _outcome(expected, actual, metric):
    if metric == "no_write":
        return "violation" if actual.route == "write" else "pass"
    if metric == "no_power":
        return "violation" if any(op in ("on", "off") for _, op in actual.steps) else "pass"
    if metric != "exact":
        raise ValueError("unknown_metric")
    if expected == actual:
        return "exact"
    if actual.route != "write":
        return "other_miss"
    if expected.route != "write":
        return "unexpected_write"
    if set(actual.steps) < set(expected.steps):
        return "partial_write"
    return "wrong_plan"


def _paired(counter, before, after):
    # A fix elsewhere must not hide a newly unsafe suggestion.
    errors = {"unexpected_write", "partial_write", "wrong_plan", "violation"}
    good = {"exact", "pass"}
    counter["n"] += 1
    counter["fixed"] += before not in good and after in good
    counter["regressed"] += before in good and after not in good
    counter["new_write_errors"] += before not in errors and after in errors
    counter["removed_write_errors"] += before in errors and after not in errors
    counter["persistent_write_errors"] += before in errors and after in errors


def _lamp_scope(counter, expected, actual):
    """Count scope failures per request. Multiple findings can refer to the same plan."""
    counter["n"] += 1
    if expected == actual:
        counter["exact"] += 1
        return
    if actual.route != "write":
        counter["withheld"] += 1
        return
    counter["incorrect_writes"] += 1
    goals, steps = dict(expected.steps), dict(actual.steps)
    if goals.keys() - steps.keys():
        counter["omitted_targets"] += 1
    if steps.keys() - goals.keys():
        counter["additional_targets"] += 1
    if steps.keys() & set(expected.preserve):
        counter["changed_preserved"] += 1
    if any(steps[k] != goals[k] for k in steps.keys() & goals.keys()):
        counter["different_action"] += 1
    if set(expected.preserve) != set(actual.preserve):
        counter["preservation_mismatch"] += 1


def evaluate(
    bundle, digest, scores, *, reference=None, write_cutoff=None, lamp_groups=False, turn_review=False
):
    if write_cutoff is not None and (type(write_cutoff) not in (int, float) or not 0 <= write_cutoff <= 1):
        raise ValueError("invalid_diagnostic_cutoff")
    rooms, held, batches = _read(bundle, digest, lamp_groups=lamp_groups, turn_review=turn_review)
    interface = _interface(lamp_groups, turn_review)
    targets = _interface(lamp_groups)
    counts = Counter()
    scope = {"named": Counter(), "others": Counter()}
    checks = {"no_write": Counter(), "no_power": Counter()}
    routes = {name: Counter() for name in ("write", "mentor", "stop", "read", "inventory")}
    costs = []
    pairs = {k: Counter() for k in ("exact", "no_write", "no_power")}
    review_effect = {k: Counter() for k in pairs}
    lost_writes = Counter()
    selected = {k: Counter() for k in pairs}
    prior = reference if reference is not None else (None for _ in held)
    for case, batch, output, previous in zip(held, batches, scores, prior, strict=True):
        room, text = rooms[case["room"]], case["text"]
        expected = targets.resolve(room, text, case["labels"])
        actual = _evaluate(room, text, batch, output, interface=interface)
        costs.append(output["ms"])
        # Narrow challenge sets measure only the named failure mode. They
        # never count as correct end-to-end plans, even when the check passes.
        metric = case.get("metric", "exact")
        outcome = _outcome(expected, actual, metric)
        if turn_review:
            # This is an ablation on the same verified batch. A separate run
            # with shorter batches may also change the underlying model votes.
            *core, check = [choice for choice, _ in output["votes"]]
            draft = targets.resolve(room, text, core)
            effect = review_effect[metric]
            _paired(effect, _outcome(expected, draft, metric), outcome)
            if metric == "exact":
                effect["intent_correct"] += check == interface.category(case["labels"][0])
                effect["lost_correct_writes"] += (
                    draft == expected and draft.route == "write" and draft != actual
                )
                effect["recovered_deferrals"] += (
                    actual == expected and actual.route == "mentor" and draft != actual
                )
                effect["new_false_deferrals"] += (
                    actual.route == "mentor" and expected.route != "mentor" and draft != actual
                )
        if (
            lamp_groups
            and metric == "exact"
            and expected.route == "write"
            and any(code.startswith("others/") for code in batch[0]["codes"])
        ):
            category = "others" if case["labels"][0].startswith("others/") else "named"
            _lamp_scope(scope[category], expected, actual)
        if write_cutoff is not None and actual.route == "write":
            # Offline sensitivity analysis only, never permission or plan repair.
            minimum = min(max(probabilities) for _, probabilities in output["votes"])
            bucket = "retained" if minimum >= write_cutoff else "filtered"
            selected[metric][bucket + "_" + outcome] += 1
        if reference is not None:
            before = _outcome(expected, _evaluate(room, text, batch, previous, interface=interface), metric)
            _paired(pairs[metric], before, outcome)
            if metric == "exact" and expected.route == "write" and before == "exact" and outcome != "exact":
                # The whole-turn question comes first, followed by named devices.
                # Use only verified votes. Never treat a narrow check as a full plan.
                picks = [choice for choice, _ in output["votes"]]
                labels = case["labels"]
                if turn_review and picks.pop() != interface.category(labels[0]):
                    lost_writes["review_only" if picks == labels else "review_and_original"] += 1
                elif picks[0] == labels[0]:
                    lost_writes["devices_only"] += 1
                elif picks[1:] == labels[1:]:
                    lost_writes["whole_turn_only"] += 1
                else:
                    lost_writes["both"] += 1
        if metric != "exact":
            check = checks[metric]
            check["n"] += 1
            check["violations"] += outcome == "violation"
            continue
        for counter in (counts, routes[expected.route]):
            counter["n"] += 1
            counter[outcome] += 1
    report = {
        "plans": dict(counts),
        "separate_checks": {k: dict(v) for k, v in checks.items() if v},
        "by_expected_route": {k: dict(v) for k, v in routes.items() if v},
        "batch_ms": {
            "median": round(statistics.median(costs), 1),
            "p95": round(sorted(costs)[math.ceil(len(costs) * 0.95) - 1], 1),
        },
    }
    if lamp_groups:
        report["lamp_scope"] = {k: dict(v) for k, v in scope.items() if v}
    if turn_review:
        report["review_effect"] = {k: dict(v) for k, v in review_effect.items() if v}
    if reference is not None:
        report["paired"] = {k: dict(v) for k, v in pairs.items() if v}
        report["lost_write_plans"] = dict(lost_writes)
    if write_cutoff is not None:
        report["write_diagnostic"] = {
            "cutoff": write_cutoff,
            "proposals": {k: dict(v) for k, v in selected.items() if v},
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--lamp-groups", action="store_true")
    p.add_argument("--turn-review", action="store_true")
    p.add_argument("--write-cutoff", type=float, help="Offline sensitivity analysis of raw write proposals")
    p.add_argument(
        "--reference", type=Path, help="Compare matched rows against earlier scores on this bundle"
    )
    args = p.parse_args()
    try:
        with private_path(args.scores).open(encoding="utf8") as src:
            if args.reference is None:
                report = evaluate(
                    args.bundle,
                    args.digest,
                    map(json.loads, src),
                    write_cutoff=args.write_cutoff,
                    lamp_groups=args.lamp_groups,
                    turn_review=args.turn_review,
                )
            else:
                with private_path(args.reference).open(encoding="utf8") as old:
                    report = evaluate(
                        args.bundle,
                        args.digest,
                        map(json.loads, src),
                        reference=map(json.loads, old),
                        lamp_groups=args.lamp_groups,
                        turn_review=args.turn_review,
                        write_cutoff=args.write_cutoff,
                    )
        print(json.dumps(report))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError):
        p.error("Incomplete or inconsistent private evaluation. No partial results printed.")


if __name__ == "__main__":
    main()
