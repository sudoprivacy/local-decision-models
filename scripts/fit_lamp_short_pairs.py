"""Offline-only updates for an existing three-view whole-lamp classifier."""

import numpy as np
from home_power_purpose_probe import normalized


def fit(old, old_labels, new, new_labels, views, *, pairwise):
    """Fit an additive update while keeping old predictions as training targets.

    A unit of evidence is one complete power/feature pair. The pairwise variant
    learns from the change in object, removing phrasing shared by both inputs.
    The control uses both inputs independently. Both use the original centers
    and the median signed training margin of the original joint readout.
    """
    a, b = np.asarray(old), np.asarray(new)
    if (a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:]
            or a.shape[1] != 3 or not a.shape[2] or len(views) != 3
            or len(old_labels) != len(a) or len(new_labels) != len(b)
            or not len(a) or not len(b) or type(pairwise) is not bool):
        raise ValueError("Expected complete three-view training groups")
    if (set(old_labels) != {"power", "feature"}
            or old_labels.count("power") != old_labels.count("feature")
            or list(new_labels) != ["power", "feature"] * (len(b) // 2)):
        raise ValueError("Expected a balanced base and ordered object pairs")
    if any(v.shape != a.shape[2:] or not np.isfinite(v).all()
           for center, weight in views for v in (center, weight)):
        raise ValueError("Invalid object projections")

    def project(rows):
        return np.hstack([normalized(rows[:, i], c) for i, (c, _) in enumerate(views)])

    previous = np.concatenate([w for _, w in views])
    prior = project(a)
    signs = np.array([1.0 if k == "feature" else -1.0 for k in old_labels])
    scale = np.median(signs * (prior @ previous))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Original readout does not separate the training groups")
    update = project(b)
    if pairwise:
        update = (update[1::2] - update[::2]) / np.sqrt(2)
        target = np.full(len(update), np.sqrt(2) * scale)
    else:
        target = np.tile([-scale, scale], len(b) // 2)
    # Match the original ridge penalty of 0.1 on the mean of the three kernels.
    design = np.vstack([prior, update])
    residual = np.concatenate([np.zeros(len(a)), target - update @ previous])
    gram = design @ design.T
    gram.flat[::len(gram) + 1] += 0.3
    weights = previous + design.T @ np.linalg.solve(gram, residual)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid fitted weights")
    return tuple((c.copy(), v) for (c, _), v in zip(views, np.split(weights, 3), strict=True))
