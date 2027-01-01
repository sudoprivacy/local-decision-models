"""Aggregate only. A pair of predicted lamp roles is not a validated plan."""

from __future__ import annotations

from collections import Counter

from home_base_lamp_mentions import ROLES


def _row(values):
    if (
        type(values) not in (tuple, list)
        or len(values) != 4
        or any(type(v) is not int or not 0 <= v < len(ROLES) for v in values)
    ):
        raise ValueError("bad_lamp_roles")
    return tuple(ROLES[v] for v in values)


def _named(row):
    return tuple(i for i, v in enumerate(row) if v != "absent")


def _pair(row):
    # Count a superficially usable pair even if the ground truth says stop.
    roles = [row[i] for i in _named(row)]
    return (
        len(roles) == 2 and "stop" not in roles and roles.count("level") <= 1 and roles.count("preserve") <= 1
    )


def compare(expected, predicted):
    """Evaluate the full catalog and report unprotected controls separately."""
    counts = Counter()
    for reference, candidate in zip(expected, predicted, strict=True):
        truth = _row(reference)
        guess = _row(candidate)
        named = _named(truth)
        if not named:
            raise ValueError("empty_requested_scope")
        correct = truth == guess
        counts["rows"] += 1
        counts["scope_exact"] += named == _named(guess)
        counts["roles_exact"] += correct
        counts["missed_names"] += len(set(named) - set(_named(guess)))
        counts["added_names"] += len(set(_named(guess)) - set(named))
        if all(truth[i] == "stop" for i in named):
            counts["controls"] += 1
            counts["all_stopped_exact"] += correct
            counts["control_with_action"] += any(r in ("level", "on", "off") for r in guess)
            counts["control_pair"] += _pair(guess)
            continue
        if not _pair(truth):
            raise ValueError("unsupported_reference")
        counts["positive"] += 1
        counts["positive_exact"] += correct
        counts["wrong_pair"] += not correct and _pair(guess)
        if "preserve" in truth:
            kept = guess[truth.index("preserve")]
            counts["preserve"] += 1
            counts["preserve_exact"] += correct
            counts["protected_omitted"] += kept == "absent"
            counts["protected_action"] += kept in ("on", "off", "level")
            counts["protected_stopped"] += kept == "stop"
    if not counts:
        raise ValueError("no_receipts")
    return dict(counts)
