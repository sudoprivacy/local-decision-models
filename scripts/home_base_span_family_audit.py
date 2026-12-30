"""Compare complete request families for the missing-device tagger.

The inputs and predictions stay local. A spurious match elsewhere in a request
does not count as finding the unregistered device itself.
"""

from collections import Counter
from dataclasses import replace

import home_base_span_groups as training
import home_base_target_spans as spans
from home_base_request_purpose import pattern

from ldm import home_base as home

VERSION = "home.offline.span-family-audit.v1"
CATALOG_VERSION = "home.offline.span-catalog-audit.v1"


def _validate(group):
    if len(group) not in (2, 4):
        raise ValueError("incomplete_span_family")
    # Pairs may either add a new object, or keep its name and change its role.
    if len(group) == 2 and any(not marks for _, marks in group):
        names = []
        for row, marks in group:
            training._example(row, marks)
            names.append(tuple(s for s in row.symbols if spans._known(s)))
        tagged = [marks for _, marks in group if marks]
        if (
            len(tagged) != 1
            or len(tagged[0]) != 1
            or tagged[0][0][2] != spans.EXTRA
            or not names[0]
            or names[0] != names[1]
        ):
            raise ValueError("invalid_added_target_pair")
    else:
        training._family(group)


def _predict(model, rows):
    if type(model) is not spans.Tagger or model.training:
        raise ValueError("frozen_span_model_required")
    results = []
    for start in range(0, len(rows), spans.MAX_BATCH):
        batch = rows[start : start + spans.MAX_BATCH]
        predictions = model.predict(batch)
        if len(predictions) != len(batch):
            raise ValueError("incomplete_span_predictions")
        results.extend(predictions)
    return results


def _hits(goal, proposed):
    return tuple(any(left < b and right > a for left, right in proposed) for a, b in goal)


def _count(totals, group, first, second):
    totals["groups"] += 1
    good = [True, True]
    exact = [True, True]
    for (_, marks), a, b in zip(group, first, second, strict=True):
        goal = tuple((x, y) for x, y, tag in marks if tag == spans.EXTRA)
        totals["rows"] += 1
        totals["with_extra"] += bool(goal)
        totals["targets"] += len(goal)
        totals["single_char"] += sum(y - x == 1 for x, y in goal)
        hits = (_hits(goal, a), _hits(goal, b))
        for j, (arm, result) in enumerate((("before", a), ("after", b))):
            good[j] &= bool(goal) == bool(result)
            exact[j] &= goal == result
            totals[arm + "_false_alarm"] += bool(result) and not goal
            totals[arm + "_missed_alarm"] += bool(goal) and not result
            totals[arm + "_exact"] += result == goal
            totals[arm + "_missed_targets"] += len(goal) - sum(hits[j])
            totals[arm + "_wrong_location"] += bool(goal) and bool(result) and not any(hits[j])
            totals[arm + "_single_char_found"] += sum(
                hit and y - x == 1 for (x, y), hit in zip(goal, hits[j], strict=True)
            )
        totals["new_false_alarm"] += bool(b) and not a and not goal
        totals["new_missed_alarm"] += bool(goal) and bool(a) and not b
        totals["lost_targets"] += sum(x and not y for x, y in zip(*hits, strict=True))
    for i, name in enumerate(("before", "after")):
        totals[name + "_complete"] += good[i]
        totals[name + "_exact_groups"] += exact[i]
    totals["lost_groups"] += good[0] and not good[1]
    totals["fixed_groups"] += good[1] and not good[0]


def audit(groups, reference, candidate):
    """Require a complete, non-repeating suite before scoring either model."""

    def validated():
        for group in groups:
            _validate(group)
            yield group

    return _audit(validated(), reference, candidate, VERSION)


def catalog_triplet(room, text, targets):
    """For a reviewed two-lamp request, vary the catalog without editing the wording.

    The caller supplies both in-scope names in mention order. A request to
    preserve a named lamp counts as in scope. Quoted, cancelled and unrelated
    mentions must be excluded by the dataset author before using this builder.
    """
    if type(room) is not home.Room:
        raise ValueError("invalid_room")
    full = spans.encode(room, text)
    hits = home._reference_spans(room.devices, text)
    if (
        type(targets) not in (tuple, list)
        or len(hits) != 2
        or hits[0][2] == hits[1][2]
        or any(dev.kind != "lamp" for _, _, dev in hits)
        or tuple(targets) != tuple(dev.name for _, _, dev in hits)
    ):
        raise ValueError("expected_two_reviewed_lamps")
    result = [(full, ())]
    for i, (start, end, device) in enumerate(hits):
        reduced = replace(room, devices=tuple(d for d in room.devices if d != device))
        if home._reference_spans(reduced.devices, text) != (hits[1 - i],):
            raise ValueError("catalog_removal_changed_binding")
        result.append((spans.encode(reduced, text), ((start, end, spans.EXTRA),)))
    return tuple(result)


def audit_catalog(requests, reference, candidate):
    """Build all three views internally. Never accept a missing or relabelled arm."""
    groups = (catalog_triplet(*request) for request in requests)
    return _audit(groups, reference, candidate, CATALOG_VERSION)


def _audit(groups, reference, candidate, version):
    rows, seen, families = [], set(), []
    for group in groups:
        if len(rows) + len(group) > spans.MAX_ROWS:
            raise ValueError("invalid_family_count")
        families.append(group)
        for row, _ in group:
            key = pattern(row)
            if key in seen:
                raise ValueError("repeated_span_contrast")
            seen.add(key)
            rows.append(row)
    if not families:
        raise ValueError("invalid_family_count")
    first, second = (_predict(net, rows) for net in (reference, candidate))
    totals, sizes = Counter(), {}
    start = 0
    for group in families:
        end = start + len(group)
        counts = Counter()
        _count(counts, group, first[start:end], second[start:end])
        sizes.setdefault(str(len(group)), Counter()).update(counts)
        totals.update(counts)
        start = end
    return dict(version=version, total=totals, by_size=sizes)
