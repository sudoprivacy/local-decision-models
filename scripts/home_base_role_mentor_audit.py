"""Replay two blinded local models. No serving, device or training interface.

The mentor evaluates scope only. Its four choices cannot represent a group of
unmentioned devices. Measure abstention recovery and a separate veto of named
writes; never equate agreement on targets with a correct operation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass

import home_base_lamp_groups as group
import home_base_role_mentor as mentor
import home_base_turn as turn
from home_base_grade import _evaluate, _outcome, _paired

from ldm import home_base as h


@dataclass(frozen=True)
class Trial:
    original: h.Decision
    recovery: h.Decision
    veto: h.Decision
    scope: int | None = None
    check_stop: bool = False
    check_write: bool = False


def question(room, text):
    names = tuple(d.name for d in h._references(room, text))
    if len(names) != 2:
        return None
    mentor.request(text, names)
    return text, names


def digest(query):
    """Match the isolated scorer's serialized (utterance, ordered names)."""
    return hashlib.sha256(json.dumps(query, ensure_ascii=False).encode()).hexdigest()


def evidence(query, row):
    if (
        type(row) is not list
        or len(row) != 4
        or type(row[0]) is not int
        or row[0] < 0
        or row[1] != digest(query)
        or type(row[3]) not in (int, float)
        or not math.isfinite(row[3])
        or row[3] <= 0
    ):
        raise ValueError("mentor_evidence_mismatch")
    return mentor.extract(row[2])


def _retain(room, text, batch, labels, scope):
    if scope not in (1, 2):
        return None
    # A scene may include the other endpoint. The replay has no expansion.
    if any(d.kind == "scene" for d in h._references(room, text)):
        return None
    selected = scope - 1
    op = labels[1 + selected]
    other = 2 - selected
    if "preserve" not in batch[other]["codes"]:
        return None
    # A stopped route is distinct from a single-action route with too many
    # steps. Scope agreement cannot turn the other endpoint's conflicting
    # vote into a preserve vote. A tied route supplies no decision at all.
    if labels[0] is None or (labels[0] == "stop" and labels[other] != "preserve"):
        return None
    if op in (None, "stop", "preserve", "motion", "lux", "status", "run"):
        return None
    actions = ["preserve", "preserve"]
    actions[selected] = op
    draft = group.resolve(room, text, ["one", *actions])
    if draft.route == "write" and len(draft.steps) == len(draft.preserve) == 1:
        return draft
    return None


def compare(room, text, response, row):
    """Use only recorded 9B operations. Neither alternative can replace an active plan with another."""
    batch = turn.questions(room, text)
    base = _evaluate(room, text, batch, response, interface=turn)
    query = question(room, text)
    if query is None:
        if row is not None:
            raise ValueError("unexpected_mentor_record")
        return Trial(base, base, base)
    scope = evidence(query, row)
    return compare_scope(room, text, batch, base, response, scope)


def compare_scope(room, text, batch, base, response, scope):
    """Compare a separately scored role after validating the original 9B batch."""
    if type(scope) is not int or scope not in range(4):
        raise ValueError("invalid_scope")
    names = tuple(d.name for d in h._references(room, text))
    if len(names) != 2:
        raise ValueError("two_named_targets_required")
    labels = [pair[0] for pair in response["votes"]]
    if labels[-1] != "named_now":
        return Trial(base, base, base, scope)
    if base.route == "stop":
        proposal = _retain(room, text, batch, labels, scope)
        return Trial(base, proposal or base, base, scope, check_stop=True)
    if base.route == "write":
        changed = {name for name, _ in base.steps}
        if not changed or changed - set(names):
            raise ValueError("invalid_named_write")
        mask = sum(1 << i for i, name in enumerate(names) if name in changed)
        veto = base if mask == scope else h.Decision("stop")
        return Trial(base, base, veto, scope, check_write=True)
    return Trial(base, base, base, scope)


def index_evidence(queries, records):
    """Check a frozen, deduplicated batch in scoring order before any lookup."""
    answers = {}
    for i, (q, row) in enumerate(zip(queries, records, strict=True)):
        if q is None:
            raise ValueError("missing_query")
        text, names = q
        mentor.request(text, names)
        key = (text, tuple(names))
        evidence(key, row)
        if row[0] != i or key in answers:
            raise ValueError("invalid_mentor_batch")
        answers[key] = row
    if not answers:
        raise ValueError("empty_mentor_batch")
    return answers


def summarize(cases, answers):
    """Return only aggregate counters, never questions or device names.

    Cases contain (room, text, expected decision, metric, original scores).
    Call after scoring both blind inputs. Keep separate counts by metric.
    """
    result = {}
    for room, text, expected, metric, response in cases:
        query = question(room, text)
        trial = compare(room, text, response, answers.get(query))
        before = _outcome(expected, trial.original, metric)
        by_trial = result.setdefault(metric, {"recovery": Counter(), "veto": Counter()})
        for kind, asked, candidate in (
            ("recovery", trial.check_stop, trial.recovery),
            ("veto", trial.check_write, trial.veto),
        ):
            c = by_trial[kind]
            after = _outcome(expected, candidate, metric)
            _paired(c, before, after)
            c["asked"] += asked
            c["changed"] += candidate != trial.original
            c["correct_before"] += before in ("exact", "pass")
            c["correct_after"] += after in ("exact", "pass")
            c["correct_write_lost"] += (
                before == "exact" and trial.original.route == "write" and after != "exact"
            )
    if not result:
        raise ValueError("missing_cases")
    return result
