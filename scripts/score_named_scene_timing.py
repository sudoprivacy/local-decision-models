"""Measure timing readouts on frozen 9B features, with no call to a device or scheduler."""

from collections import Counter

from home_lamp_layer_score import consensus, kernels, predict

LABELS = {"now", "later", "other"}


def agreement(primary, immediate):
    """One head distinguishes all three categories, one only distinguishes now."""
    if len(primary) != len(immediate):
        raise ValueError("Misaligned answers")
    return [
        kind if kind in LABELS and binary == ("now" if kind == "now" else "passive") else "unknown"
        for kind, binary in zip(primary, immediate, strict=True)
    ]


def estimate(features, training):
    """Do not accept labels for any rows after the training partition."""
    if (features.ndim != 4 or features.shape[1:3] != (4, 3) or len(features) <= len(training)
            or set(training) != LABELS):
        raise ValueError("Expected 4 layers, 3 views and a complete training prefix")
    binary = ["now" if k == "now" else "passive" for k in training]
    layers = []
    # Feature layout is layers 8, 16, 24 and final. Use the last three.
    for index in (1, 2, 3):
        votes = []
        for pool in range(3):
            gram, cross = kernels(features[:, index, pool], len(training), len(training))
            votes.append([predict(gram, cross, truth) for truth in (training, binary)])
        layers.append([consensus(v) for v in zip(*votes, strict=True)])
    primary, immediate = (consensus(v) for v in zip(*layers, strict=True))
    return agreement(primary, immediate)


def report(truth, proposed):
    """For historical binary cases only assess the decision to act immediately."""
    if not truth or len(truth) != len(proposed):
        raise ValueError("An answer for every trial is required")
    counts = Counter()
    for target, actual in zip(truth, proposed, strict=True):
        if target not in LABELS | {"negative"} or actual not in LABELS | {"unknown"}:
            raise ValueError("Unexpected label")
        counts[target, actual] += 1
    return {expected: {k: counts[expected, k] for k in ("now", "later", "other", "unknown")}
            for expected in ("now", "later", "other", "negative") if expected in truth}
