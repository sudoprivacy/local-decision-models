"""Replay paired 9B receipts against locally held expected positions, never on a scheduler."""

from __future__ import annotations

import math
import statistics

import home_base_cancel as direct
import home_base_cancel_fields as fields
from home_base_prepare import encoded, sha


def _check(ok):
    if not ok:
        raise ValueError("invalid_cancellation_evidence")


def _replay(module, text, tasks, receipt):
    _check(type(receipt) in (tuple, list) and len(receipt) == 3)
    digest, p, ms = receipt
    _check(type(ms) is int and 0 <= ms <= 120000)
    _check(digest == sha(encoded(module.batch(text, tasks))))
    return module.compare(text, tasks, p), ms


def _latency(times):
    return {"median_ms": statistics.median(times), "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1]}


def audit(samples):
    """Pair by exact model-visible questions, including option order and codes.

    A sample consists of text, chronological tasks, the local expected position
    (zero to leave plans alone), and the two sets of scores. Only totals leave.
    """
    methods = {
        k: dict(correct=0, missed=0, wrong_target=0, spurious=0, untouched=0)
        for k in ("forward", "strict", "fields", "consensus")
    }
    first = []
    second = []
    seen = set()
    flips = positives = 0
    for text, tasks, expected, left, right in samples:
        _check(type(expected) is int and type(tasks) is tuple and 0 <= expected <= len(tasks))
        a, ta = _replay(direct, text, tasks, left)
        b, tb = _replay(fields, text, tasks, right)
        _check(left[0] not in seen and len(seen) < 4096)
        seen.add(left[0])
        first.append(ta)
        second.append(tb)
        flips += int(a["forward"] != a["reverse"])
        positives += int(expected > 0)
        consensus = b["proposal"] if a["agreed"] == b["proposal"] else 0
        for key, candidate in (
            ("forward", a["forward"] or 0),
            ("strict", a["strict"]),
            ("fields", b["proposal"]),
            ("consensus", consensus),
        ):
            if expected == 0:
                status = "spurious" if candidate else "untouched"
            elif not candidate:
                status = "missed"
            else:
                status = "correct" if expected == candidate else "wrong_target"
            methods[key][status] += 1
    _check(0 < positives < len(seen))
    return dict(
        total=len(seen),
        requested=positives,
        order_changes=flips,
        methods=methods,
        direct_latency=_latency(first),
        fields_latency=_latency(second),
    )
