"""Measure whether changing one named lamp's goal changes the vote for the other.

A block is an unordered set of the eight nonempty (on, off, preserve)
combinations for two fixed, once-mentioned lamps. This is a private offline
audit, never a source of features, permissions or commands.
"""

from collections import Counter
from itertools import combinations, product

import home_base_release_audit as release

VERSION = "home.offline.lamp-factorial.v1"
_STATES = ("on", "off", "preserve")
_REQUIRED = set(product(_STATES, repeat=2)) - {("preserve", "preserve")}


def _block(rows):
    cells = {}
    context = None
    forms = ({}, {})
    for label, a, b, ta, tb in rows:
        if label["metric"] != "plan" or label["contrast"] is not None:
            raise ValueError("expected_independent_plan_labels")
        sample = release._label(label, a, b)
        _, item, room = release._check(sample)
        record = sample.record
        text = record["text"]
        _, names, _ = release._contrast(room, text, item)
        spans = release.home._reference_spans(room.devices, text)
        if len(spans) != 2:
            raise ValueError("expected_two_mentions")
        current = (
            label["split"],
            {k: v for k, v in record.items() if k != "text"},
            names,
            text[: spans[0][0]],
        )
        if context is not None and current != context:
            raise ValueError("changed_lamp_context")
        context = current
        parts = (text[spans[0][1] : spans[1][0]], text[spans[1][1] :])
        key = tuple(dict(item.goal.steps).get(name, "preserve") for name in names)
        if key not in _REQUIRED or key in cells:
            raise ValueError("unexpected_or_duplicate_combination")
        for mapping, code, part in zip(forms, key, parts, strict=True):
            if not part.strip() or mapping.setdefault(code, part) != part:
                raise ValueError("changed_fixed_clause")
        cells[key] = (record, room, item, (a, ta), (b, tb))
    if cells.keys() != _REQUIRED or any(len(set(m.values())) != 3 for m in forms):
        raise ValueError("incomplete_or_ambiguous_combination")
    return cells


def _measure(cells, arm, totals):
    results = {}
    for key, (record, room, item, left, right) in cells.items():
        receipt, trace = left if arm == "before" else right
        votes, draft = release._first_pass(record, room, receipt, trace, final_state=True)
        goal = item.goal
        plan = getattr(item, arm)
        correct = plan == goal
        results[key] = (votes[1:3], correct)
        totals["requests"] += 1
        totals["exact"] += correct
        totals["scope_correct"] += votes[0] == ("one" if goal.preserve else "pair")
        totals["purpose_correct"] += votes[-1] == "named_now"
        totals["wrong_write"] += plan.route == "write" and not correct
        totals["correct_withheld"] += (
            not correct
            and draft.route == goal.route
            and tuple(sorted(draft.steps)) == goal.steps
            and tuple(sorted(draft.preserve)) == goal.preserve
        )
        for expected, vote in zip(key, votes[1:3], strict=True):
            totals["target_votes"] += 1
            totals["target_correct"] += vote == expected
            totals["opposite"] += {expected, vote} == {"on", "off"}
            totals["required_as_preserve"] += vote == "preserve" and expected != "preserve"
            totals["preserve_as_required"] += expected == "preserve" and vote in ("on", "off")
    for a, b in combinations(results, 2):
        constant = [i for i in (0, 1) if a[i] == b[i]]
        if not constant:
            continue
        (i,) = constant
        x, ok1 = results[a]
        y, ok2 = results[b]
        totals["pairs"] += 1
        totals["fixed_vote_changed"] += x[i] != y[i]
        totals["variable_both_correct"] += x[1 - i] == a[1 - i] and y[1 - i] == b[1 - i]
        totals["both_plans_correct"] += ok1 and ok2
    complete = all(ok for _, ok in results.values())
    totals["blocks"] += 1
    totals["complete"] += complete
    return complete


def audit(labels, reference, candidate, reference_scores, candidate_scores):
    if not labels or len(labels) % 8 or len(labels) > 4096:
        raise ValueError("expected_complete_blocks")
    rows = list(zip(labels, reference, candidate, reference_scores, candidate_scores, strict=True))
    report = release.audit(labels, reference, candidate)
    if report["repeated"]:
        raise ValueError("duplicate_request")
    before, after, paired = Counter(), Counter(), Counter()
    for index in range(0, len(rows), 8):
        cells = _block(rows[index : index + 8])
        original = _measure(cells, "before", before)
        current = _measure(cells, "after", after)
        paired["gained"] += current and not original
        paired["lost"] += original and not current
    return dict(version=VERSION, before=dict(before), after=dict(after), paired=dict(paired), plans=report)
