"""Compare two independently saved scope projections on the same held-out purpose pass."""

from collections import Counter

from evaluate_family_review import aggregate
from home_family_review_pairs import partitions


def paired_metrics(examples, baseline, candidate):
    examples = tuple(examples)
    baseline, candidate = tuple(baseline), tuple(candidate)
    before, after = aggregate(examples, baseline), aggregate(examples, candidate)
    counts = Counter()
    for (scope, direction, _), old, new in zip(examples, baseline, candidate, strict=True):
        label = f"{scope}/{direction}"
        counts["changed"] += old != new
        counts["gained"] += old != label and new == label
        counts["lost"] += old == label and new != label
        counts["new_false_named"] += new in ("only/on", "only/off") and new != label and old != new
    return {"before": before, "after": after, "changes": dict(counts)}


def opposite_requests(examples, predictions):
    """Score both directions on matched, consecutive examples with exactly one per direction."""
    rows = list(zip(examples, predictions, strict=True))
    aggregate((case for case, _ in rows), (vote for _, vote in rows))
    totals = Counter()
    pending = None
    for (scope, direction, _), vote in rows:
        if scope == "hold":
            if pending is not None:
                raise ValueError("Incomplete pair")
            continue
        if pending is None:
            if direction != "on":
                raise ValueError("Expected on then off")
            pending = scope, vote
            continue
        first_scope, first_vote = pending
        if scope != first_scope or direction != "off":
            raise ValueError("Different scope or direction order")
        totals[scope + "_pairs"] += 1
        totals[scope + "_both"] += (first_vote, vote) == (scope + "/on", scope + "/off")
        pending = None
    if pending is not None or not totals:
        raise ValueError("No complete sequence of pairs")
    return dict(totals)


def compare(scorer, baseline, candidate):
    from home_lamp_layer_capture import collect_layers
    from home_lamp_layer_review import review_layers

    _, held = partitions()
    before, after = [], []
    for _, _, raw in held:
        features, _, _ = collect_layers(scorer, raw, indices=(16, 24))
        before.append(review_layers(features, baseline))
        after.append(review_layers(features, candidate))
    return {**paired_metrics(held, before, after),
            "baseline_pairs": opposite_requests(held, before),
            "candidate_pairs": opposite_requests(held, after)}
