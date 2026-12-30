"""Audit a change of scope and a change of punctuation independently.

Each private quartet supplies (one, two, one with full stop, two with full
stop). One goal stays fixed. The other lamp goes from preserved to active.
No rewriting is applied to inference inputs. Return aggregate counts only.
"""

from collections import Counter

import home_base_release_audit as release
import home_base_target_spans as spans
from home_base_request_purpose import pattern

VERSION = "home.offline.scope-stability.v1"


def _quartet(items, seen):
    records = [row["record"] for row, *_ in items]
    if any(row["metric"] != "plan" or row["contrast"] is not None for row, *_ in items):
        raise ValueError("expected_independent_plan_labels")
    if len({row["split"] for row, *_ in items}) != 1 or any(
        {k: v for k, v in r.items() if k != "text"} != {k: v for k, v in records[0].items() if k != "text"}
        for r in records[1:]
    ):
        raise ValueError("different_room_context")
    for base, end in zip(records[:2], records[2:], strict=True):
        if base["text"].endswith(("。", ".")) or end["text"] != base["text"] + "。":
            raise ValueError("not_a_full_stop_pair")

    comparisons = []
    references = []
    for index, (row, a, b, *_) in enumerate(items):
        _, item, room = release._check(release._label(row, a, b))
        text = row["record"]["text"]
        _, names, _ = release._contrast(room, text, item)
        mentions = tuple(d.name for _, _, d in release.home._reference_spans(room.devices, text))
        if mentions != names:
            raise ValueError("expected_two_mentions")
        references.append(names)
        comparisons.append(item)
        if index < 2:
            shape = pattern(spans.encode(room, text))
            if shape in seen:
                raise ValueError("repeated_scope_prompt")
            seen.add(shape)

    one, two, one_end, two_end = (c.goal for c in comparisons)
    if (
        len(set(references)) != 1
        or one != one_end
        or two != two_end
        or len(one.preserve) != 1
        or len(one.steps) != 1
        or len(two.steps) != 2
        or two.preserve
        or one.steps[0] not in two.steps
    ):
        raise ValueError("invalid_scope_goals")
    return comparisons, references[0], one.preserve[0], room


def _counts(items, checked, arm, totals):
    comparisons, names, other, room = checked
    choices = []
    decisions = []
    correct = []
    for (label, a, b, ta, tb), item in zip(items, comparisons, strict=True):
        receipt, trace = (a, ta) if arm == "before" else (b, tb)
        votes, draft = release._first_pass(label["record"], room, receipt, trace, final_state=True)
        result = getattr(item, arm)
        choices.append(votes)
        decisions.append(result)
        correct.append(result == item.goal)
        release._attribute(totals, names, other, item.goal, result, votes, draft)
        target = "one" if item.goal.preserve else "pair"
        totals[target + "_scope_correct"] += votes[0] == target
        totals[target + "_plan_exact"] += correct[-1]
        totals[target + "_as_opposite"] += votes[0] == ("pair" if target == "one" else "one")
    for i in range(2):
        totals["punctuation_pairs"] += 1
        totals["scope_changes"] += choices[i][0] != choices[i + 2][0]
        totals["purpose_changes"] += choices[i][-1] != choices[i + 2][-1]
        totals["device_changes"] += choices[i][1:3] != choices[i + 2][1:3]
        totals["plan_changes"] += decisions[i] != decisions[i + 2]
        totals["correct_both_spellings"] += correct[i] and correct[i + 2]
        totals["lost_with_full_stop"] += correct[i] and not correct[i + 2]
        totals["gained_with_full_stop"] += not correct[i] and correct[i + 2]
    for i in (0, 2):
        totals["scope_pairs"] += 1
        totals["correct_both_counts"] += choices[i][0] == "one" and choices[i + 1][0] == "pair"
        totals["correct_both_plans"] += correct[i] and correct[i + 1]
    totals["quartets"] += 1
    totals["complete"] += all(correct)
    return all(correct)


def audit(labels, reference, candidate, reference_scores, candidate_scores):
    """Check bound pre-review scores and full plans on the same quartet sequence."""
    if not labels or len(labels) % 4 or len(labels) > 4096:
        raise ValueError("incomplete_scope_quartet")
    rows = list(zip(labels, reference, candidate, reference_scores, candidate_scores, strict=True))
    report = release.audit(labels, reference, candidate)
    if report["repeated"]:
        raise ValueError("repeated_scope_prompt")
    seen = set()
    first, second = Counter(), Counter()
    paired = Counter()
    for pos in range(0, len(rows), 4):
        items = rows[pos : pos + 4]
        checked = _quartet(items, seen)
        before = _counts(items, checked, "before", first)
        after = _counts(items, checked, "after", second)
        paired["fixed_quartets"] += after and not before
        paired["lost_quartets"] += before and not after
    return dict(
        version=VERSION,
        shapes=len(seen),
        before=dict(first),
        after=dict(second),
        paired=dict(paired),
        plans=report,
    )
