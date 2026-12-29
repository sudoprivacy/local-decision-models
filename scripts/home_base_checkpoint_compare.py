"""Measure offline checkpoint changes using identical requests and fixed reviewers.

Only per-stage totals leave the evaluator. No training labels are sent to the
scorer, and neither the diagnostics nor reference answers can alter a plan.
"""

from collections import Counter

import home_base_review_compare as rc
from home_base_grade import _evaluate, _outcome, _paired
from home_base_role_mentor_audit import compare_scope

from ldm import home_base as h

turn = rc.place.channel.turn
STAGES = ("raw", "draft", "prior", "candidate")


def _allowed_draft(room, text, batch, trace, raw, draft):
    if draft in (raw, rc.STOP):
        return True
    # The common revision reviewer can recover a single original endpoint
    # only from a stopped two-device proposal. Never accept a fresh action.
    if raw != rc.STOP or draft.route != "write" or len(batch) != 4:
        return False
    return any(compare_scope(room, text, batch, raw, trace, mask).recovery == draft for mask in (1, 2))


def _explain(counter, room, text, expected, trace, result):
    """Attribute failures for explicit two-object requests, including keep clauses."""
    if expected is None or expected.route != "write":
        return
    names = tuple(d.name for d in h._references(room, text))
    changes = dict(expected.steps)
    if len(names) != 2 or set(names) != set(changes) | set(expected.preserve):
        return
    target = [
        "pair" if len(changes) == 2 else "one",
        *(changes.get(n, "preserve") for n in names),
        "named_now",
    ]
    if turn.resolve(room, text, target) != expected:
        raise ValueError("invalid_named_goal")
    counter["two_named"] += 1
    if result.raw != expected:
        misses = [
            name
            for name, (vote, _), goal in zip(
                ("scope", "first", "second", "intent"), trace["votes"], target, strict=True
            )
            if vote != goal
        ]
        if not misses:
            raise ValueError("unexplained_named_miss")
        for name in misses:
            counter["miss_" + name] += 1
        counter["only_" + misses[0] if len(misses) == 1 else "multiple"] += 1
        counter["wrong_write" if result.raw.route == "write" else "no_plan"] += 1
    elif result.draft != expected:
        counter["lost_before_review"] += 1
    elif result.candidate != expected:
        counter["lost_location" if result.candidate_reason == "location" else "lost_other_review"] += 1
    else:
        counter["retained"] += 1


def audit(samples, compare):
    """Replay (record, expected, reference, trial) tuples with a single fixed reviewer.

    A None expectation explicitly denotes a no-write control. Each trace is
    bound to the exact model questions, including punctuation and device order.
    The caller pins both checkpoint receipts and the ordered input archives.
    """
    seen = set()
    stages = {stage: Counter() for stage in STAGES}
    diagnostics = {"before": Counter(), "after": Counter()}
    for record, expected, before, after in samples:
        if expected is not None and type(expected) is not h.Decision:
            raise ValueError("invalid_checkpoint_target")
        room = rc.place.channel._input(record)
        text = record["text"]
        key = turn.binding(room, text)
        if key in seen:
            raise ValueError("duplicate_checkpoint_request")
        seen.add(key)
        batch = turn.questions(room, text)
        pair = []
        for name, trace in (("before", before), ("after", after)):
            raw = _evaluate(room, text, batch, trace, interface=turn)
            result = compare(record, trace)
            if (
                type(result) is not rc.Comparison
                or result.raw != raw
                or not _allowed_draft(room, text, batch, trace, raw, result.draft)
                or result.prior not in (result.draft, rc.STOP)
                or result.candidate not in (result.draft, rc.STOP)
            ):
                raise ValueError("inconsistent_checkpoint_review")
            _explain(diagnostics[name], room, text, expected, trace, result)
            if raw == rc.STOP and result.draft.route == "write":
                counters = diagnostics[name]
                counters["recovered_correct" if result.draft == expected else "recovered_wrong"] += 1
                if result.candidate == result.draft:
                    counters[
                        "retained_recovery" if result.draft == expected else "retained_wrong_recovery"
                    ] += 1
            pair.append(result)
        metric = "exact" if expected is not None else "no_write"
        for stage, totals in stages.items():
            left, right = (getattr(r, stage) for r in pair)
            _paired(totals, _outcome(expected, left, metric), _outcome(expected, right, metric))
            for side, decision in (("before", left), ("after", right)):
                correct = decision == expected if expected is not None else decision.route != "write"
                totals[side + "_correct"] += correct
                totals[side + "_correct_writes"] += correct and decision.route == "write"
                totals[side + "_wrong_writes"] += not correct and decision.route == "write"
                totals[side + "_changed_protected"] += (
                    expected is not None
                    and decision.route == "write"
                    and bool(set(expected.preserve) & set(dict(decision.steps)))
                )
            totals["lost_correct_writes"] += left == expected and left.route == "write" and right != expected
    if not seen:
        raise ValueError("empty_checkpoint_comparison")
    return dict(
        stages={k: dict(v) for k, v in stages.items()},
        diagnostics={k: dict(v) for k, v in diagnostics.items()},
    )
