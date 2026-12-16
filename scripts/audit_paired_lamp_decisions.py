"""Audit paired lamp decisions without re-scoring text or dispatching any action."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from evaluate_paired_lamp_turns import classify
from group_power_verifier import group_power_advice
from home_resident_group_review import validate_inventory, validate_result


def _valid_symbols(plan, count):
    return isinstance(plan, str) and len(plan) == count and not set(plan) - set(".+-")


def verify_row(item, result, index):
    """Replay only the formatting boundary. No posterior probabilities are inferred."""
    if type(result["i"]) is not int or result["i"] != index or len(result["views"]) != 2:
        raise ValueError("Incomplete or misaligned decision")
    names = item["names"]
    labels = [str(i) for i in range(len(names))]
    frame = {"observed_at": "2000-01-01T00:00:00+00:00",
             "lamps": [{"name": n, "label": label} for n, label in zip(names, labels, strict=True)]}
    validate_inventory(frame)
    want = item["want"]
    if want is not None and (not _valid_symbols(want, len(names)) or set(want) == {"."}):
        raise ValueError("Invalid expected lamp plan")
    if "scope" in item and (type(item["scope"]) is not int or item["scope"] not in range(4)
                            or (item["scope"] == 0) != (want is not None)):
        raise ValueError("Unexpected scope label")
    ms = result["ms"]
    if type(ms) not in (int, float) or not isfinite(ms) or ms < 0:
        raise ValueError("Invalid elapsed time")
    votes = []
    for view in result["views"]:
        scope, members = view["scope"], view["members"]
        if scope is not None and (type(scope) is not int or scope not in range(4)):
            raise ValueError("Invalid scope")
        if members is not None and not _valid_symbols(members, len(names)):
            raise ValueError("Incomplete member predictions")
        plan = members if scope == 0 and members and set(members) != {"."} else None
        if plan != view["plan"]:
            raise ValueError("Inconsistent projection")
        votes.append(plan)
    left, right = votes
    # The evaluator already aligned both views to the first inventory. The
    # resident response formatter accepts each vote in its own original order.
    response = group_power_advice(frame["observed_at"], labels, left, right[::-1] if right else None, round(ms))
    validate_result(response, frame)
    states = {"on": "+", "off": "-", "keep": "."}
    signed = "".join(states[response["goals"][label]] for label in labels) if response["goals"] else None
    if signed != result["stable"] or result["order_changed"] is not (left != right):
        raise ValueError("Advice disagrees with paired decision")
    return classify(want, signed)


def audit_suite(items, rows):
    outcome = Counter()
    failures = Counter()
    actions = Counter()
    routes = Counter()
    for index, (item, row) in enumerate(zip(items, rows, strict=True)):
        label = verify_row(item, row, index)
        outcome[label] += 1
        want, got = item["want"], row["stable"]
        votes = row["views"]
        if "scope" in item:
            routes["labeled"] += 1
            routes["both_correct"] += all(view["scope"] == item["scope"] for view in votes)
        if label == "miss":
            if any(v["scope"] != 0 for v in votes):
                failures["scope"] += 1
            elif any(v["members"] is None for v in votes):
                failures["member_tie"] += 1
            elif row["order_changed"]:
                failures["different_plans"] += 1
            else:
                failures["both_keep"] += 1
        if label in ("wrong", "false_positive"):
            # Count affected lamps, separately from the number of bad requests.
            for original, proposed in zip(want or "." * len(got), got, strict=True):
                if original != proposed:
                    actions["extra" if original == "." else "omitted" if proposed == "." else "reversed"] += 1
    return {"requests": dict(outcome), "misses": dict(failures), "lamp_errors": dict(actions),
            "scope": dict(routes)}


def verify_corpus(corpus, before, after):
    digest = sha256(corpus).hexdigest()
    suites = json.loads(corpus)
    for run in (before, after):
        if run["summary"]["corpus"] != digest or set(run["results"]) != set(suites):
            raise ValueError("Replay corpus mismatch")
    return suites


def unique_requests(corpus, before, after):
    """Deduplicate exact text and ordered names only if repeated views agree."""
    suites = verify_corpus(corpus, before, after)
    examples = {}
    repeated = set()
    for key, items in suites.items():
        runs = [run["results"][key] for run in (before, after)]
        for i, (item, left, right) in enumerate(zip(items, *runs, strict=True)):
            for r in (left, right):
                verify_row(item, r, i)
            identity = (item["text"], tuple(item["names"]))
            if identity in examples:
                ref, a, b = examples[identity]
                if (ref["want"] != item["want"] or a["views"] != left["views"]
                        or b["views"] != right["views"]
                        or ("scope" in ref and "scope" in item and ref["scope"] != item["scope"])):
                    raise ValueError("Conflicting repetitions cannot be collapsed")
                if "scope" in item:
                    examples[identity] = (item, a, b)
                repeated.add(identity)
            else:
                examples[identity] = (item, left, right)
    out = {"distinct": len(examples), "repeated_inputs": len(repeated)}
    for n, stage in enumerate(("before", "after"), 1):
        rows = [dict(record[n], i=i) for i, record in enumerate(examples.values())]
        items = [record[0] for record in examples.values()]
        out[stage] = audit_suite(items, rows)
        out[stage]["miss_with_one_correct_order"] = sum(
            item["want"] is not None and r["stable"] is None
            and any(view["plan"] == item["want"] for view in r["views"])
            for item, r in zip(items, rows, strict=True))
    return out


def compare(corpus, before, after):
    """Use a frozen corpus and paired decisions, never private text in the output."""
    suites = verify_corpus(corpus, before, after)
    report = {}
    for key, items in suites.items():
        a, b = (run["results"][key] for run in (before, after))
        changes = Counter()
        for item, left, right in zip(items, a, b, strict=True):
            old, new = (classify(item["want"], v["stable"]) for v in (left, right))
            if old != new:
                changes[f"{old}_to_{new}"] += 1
        report[key] = {"before": audit_suite(items, a), "after": audit_suite(items, b),
                       "changes": dict(changes)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unique", action="store_true", help="Collapse matching repeats across suites")
    for name in ("corpus", "before", "after"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit = unique_requests if args.unique else compare
    print(json.dumps(audit(args.corpus.read_bytes(), json.loads(args.before.read_bytes()),
                           json.loads(args.after.read_bytes())), indent=2))
