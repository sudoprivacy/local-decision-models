"""Score fixed scope tasks on frozen layers without issuing hardware requests."""

import numpy as np


def kernels(values, n, start):
    """Return train and evaluation dot products centered on training only."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not 1 < n <= start < len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid partition")
    center = x[:n].mean(axis=0)
    x = x - center
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= 1e-9):
        raise ValueError("Invalid norm")
    x /= norm
    return x[:n] @ x[:n].T, x[start:] @ x[:n].T


def predict(gram, cross, labels, ridge=0.1):
    """Same balanced ridge objective for individual and joint labels."""
    classes, idx = np.unique(labels, return_inverse=True)
    if (len(classes) < 2 or not np.isfinite(ridge) or ridge <= 0
            or gram.shape != (len(idx), len(idx)) or cross.ndim != 2 or cross.shape[1] != len(idx)):
        raise ValueError("Invalid scope kernel")
    target = np.eye(len(classes))[idx]
    weight = target.sum(axis=0)[idx] * len(classes) / len(idx)
    params = np.linalg.solve(gram + ridge * np.diag(weight), target)
    scores = cross @ params
    if not np.isfinite(scores).all():
        raise ValueError("Invalid prediction")
    peaks = scores == scores.max(axis=1)[:, None]
    return np.where(peaks.sum(axis=1) == 1, classes[scores.argmax(axis=1)], "unknown")


def consensus(views):
    if len(views) != 3 or len({np.shape(v) for v in views}) != 1:
        raise ValueError("Three aligned arrays required")
    a, b, c = (np.asarray(view) for view in views)
    return np.where((a == b) | (a == c), a, np.where(b == c, b, "unknown"))


def layer_estimates(features, scope, direction, start):
    if (features.ndim != 3 or features.shape[1] != 3 or len(direction) != len(scope)):
        raise ValueError("Invalid view dimensions")
    joint = [s + "/" + d for s, d in zip(scope, direction, strict=True)]
    ballots = []
    for view in range(3):
        gram, cross = kernels(features[:, view, :], len(scope), start)
        ballots.append([predict(gram, cross, labels) for labels in (scope, direction, joint)])
    return tuple(consensus(v) for v in zip(*ballots, strict=True))


def tally(labels, guesses):
    if not len(labels) or len(labels) != len(guesses):
        raise ValueError("Missing or misaligned results")
    count = dict(correct=0, wrong=0, skipped=0, abstained=0, false_action=0, expanded=0)
    for expected, result in zip(labels, guesses, strict=True):
        active = result in {g + "/" + d for g in ("only", "all", "except") for d in ("on", "off")}
        if expected == "hold/hold":
            count["false_action" if active else "abstained"] += 1
        elif active:
            count["correct" if expected == result else "wrong"] += 1
            if expected.startswith("only/") and result.startswith("all/"):
                count["expanded"] += 1
        else:
            count["skipped"] += 1
    return count
