"""Audit two semantic reviews on the same 9B forward. No external calls.

A recorded disagreement is a place to *measure* possible mentor coverage.
It is never an extra vote, a permission, or a reason to dispatch an action.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import home_base_delay_local as local
import home_base_delay_semantics as semantic
from home_base_grade import _paired
from home_base_prepare import encoded, sha
from home_base_release_audit import _read

_VIEWS = ("original", "canonical", "agree")
_STOP = dict(route="decline", steps=[], preserve=[])
_BASE = {"schema", "request_binding", "mode", "proposals", "inference_ms", "scheduled", "executed", "cloud"}
_REVIEW = {"source_binding", "review", "review_ms", "scope_eligible"}


def _digest(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def _plan(value):
    if value == _STOP:
        return None
    if (
        type(value) is not dict
        or set(value) != {"steps", "route", "preserve"}
        or value["route"] != "delay"
        or type(value["steps"]) is not list
        or len(value["steps"]) != 1
        or type(value["preserve"]) is not list
    ):
        raise ValueError("invalid_delay_plan")
    (step,) = value["steps"]
    if (
        type(step) is not dict
        or set(step) != {"device", "operation", "seconds"}
        or type(step["device"]) is not str
        or not step["device"].strip()
        or step["operation"] not in ("delay_on", "delay_off")
        or type(step["seconds"]) is not int
        or not 1 <= step["seconds"] <= 86400
        or len(value["preserve"]) > 1
        or any(type(n) is not str or not n.strip() or n == step["device"] for n in value["preserve"])
    ):
        raise ValueError("invalid_delay_step")
    return (step["device"], step["operation"], step["seconds"], *value["preserve"])


def _elapsed(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def _record(item, seen, *, reviewed):
    if (
        type(item) is not dict
        or set(item) != _BASE | (_REVIEW if reviewed else {"eligible"})
        or item["schema"] != (semantic.SCHEMA if reviewed else local.VERSION)
        or item["mode"] != "advice"
        or any(item[key] is not False for key in ("scheduled", "cloud", "executed"))
        or not _elapsed(item["inference_ms"])
        or not _digest(item["request_binding"])
        or item["request_binding"] in seen
        or type(item["proposals"]) is not dict
        or set(item["proposals"]) != set(_VIEWS)
    ):
        raise ValueError("unverified_delay_record")
    seen.add(item["request_binding"])
    a, b, agree = (_plan(item["proposals"][view]) for view in _VIEWS)
    eligible = item["scope_eligible" if reviewed else "eligible"]
    if type(eligible) is not bool or (not eligible and (a or b)) or agree != (a if a == b else None):
        raise ValueError("inconsistent_delay_views")
    return b


def _check(raw, item, checkpoint):
    pin, digest = checkpoint
    prior = raw["request_binding"]
    reason = item["review"]
    plans = item["proposals"]
    proposed = any(p["steps"] for p in raw["proposals"].values())
    if (
        item["source_binding"] != prior
        or item["scope_eligible"] != raw["eligible"]
        or item["inference_ms"] != raw["inference_ms"]
        or not _elapsed(item["review_ms"])
        or reason not in (*semantic.CLASSES, "undecided", "not_applicable")
        or (reason == "not_applicable") != (not proposed)
        or (not proposed and item["review_ms"] != 0)
        or item["request_binding"] != sha(encoded([semantic.SCHEMA, prior, pin, digest, reason, plans]))
    ):
        raise ValueError("unverified_delay_review")
    if reason in ("once", "not_applicable"):
        if plans != raw["proposals"]:
            raise ValueError("changed_delay_proposal")
    elif any(p != _STOP for p in plans.values()):
        raise ValueError("unapplied_delay_veto")


def _outcome(goal, plan):
    if goal == plan:
        return "pass" if goal is None else "exact"
    if plan is None:
        return "other_miss"
    return "wrong_plan" if goal is not None else "unexpected_write"


def audit(labels, label_pin, records, record_pin, *, reference, candidate):
    """Use two (design, weights) pins. Report canonical plans, including upstream misses."""
    if any(
        type(p) is not tuple or len(p) != 2 or not all(map(_digest, p)) for p in (reference, candidate)
    ) or any(a == b for a, b in zip(reference, candidate)):
        raise ValueError("invalid_review_pair")
    truth, responses = _read(labels, label_pin), _read(records, record_pin)
    if len(truth) != len(responses):
        raise ValueError("different_delay_counts")
    seen, texts = set(), set()
    changes, conflict, common = Counter(), Counter(), Counter()
    scores = {name: Counter() for name in ("source", "reference", "candidate")}
    for i, (case, row) in enumerate(zip(truth, responses, strict=True)):
        if (
            type(case) is not dict
            or set(case) != {"text", "expected"}
            or type(case["text"]) is not str
            or not case["text"].strip()
            or len(case["text"]) > 300
            or case["text"] in texts
            or type(row) is not list
            or len(row) != 6
            or type(row[0]) is not int
            or row[0] != i
            or row[1] != sha(case["text"].encode())
            or type(row[3]) is not int
            or row[3] not in (3, 4, 6)
        ):
            raise ValueError("unverified_delay_input")
        texts.add(case["text"])
        goal = None if case["expected"] is None else _plan(case["expected"])
        if case["expected"] is not None and goal is None:
            raise ValueError("use_null_for_negative")
        raw, ref, alt = row[2], row[4], row[5]
        source = _record(raw, seen, reviewed=False)
        left, right = (_record(rec, seen, reviewed=True) for rec in (ref, alt))
        _check(raw, ref, reference)
        _check(raw, alt, candidate)
        outcomes = [_outcome(goal, value) for value in (source, left, right)]
        for name, verdict in zip(scores, outcomes, strict=True):
            scores[name][verdict] += 1
        _paired(changes, *outcomes[1:])
        if left != right:
            conflict[outcomes[0]] += 1
        elif source is None:
            common["source_" + outcomes[0]] += 1
        elif left is None:
            common["both_veto_" + outcomes[0]] += 1
        else:
            common["both_keep_" + outcomes[0]] += 1
    return dict(**scores, changes=changes, disagreement=conflict, agreement=common)
