"""Fit small residuals on existing, frozen review projections, offline only."""

import math


def adjust(features, labels, views, *, joint=False, penalty=0.5):
    """Use the original centering and thresholds. Penalize drift on correct rows.

    The task heads vote independently. For the object head the deployed decision
    is the sum of the three margins, so solve a joint least-squares problem.
    """
    import numpy as np
    from home_power_purpose_probe import normalized

    data = np.asarray(features, dtype=np.float64)
    if (data.ndim != 3 or data.shape[:2] != (len(labels), 3) or not data.shape[-1]
            or len(views) != 3 or not np.isfinite(data).all()
            or not math.isfinite(penalty) or penalty <= 0):
        raise ValueError("Expected three finite views per example and positive regularization")
    contrast = "feature" if joint else "compound"
    if (set(labels) != {"power", contrast} or labels.count("power") != labels.count(contrast)):
        raise ValueError("Expected a balanced comparison")
    target = np.array([-1.0 if label == "power" else 1.0 for label in labels])
    designs = []
    for j, (center, weight) in enumerate(views):
        if (center.shape != data.shape[-1:] or weight.shape != center.shape
                or not np.isfinite(center).all() or not np.isfinite(weight).all()):
            raise ValueError("Projection does not match features")
        designs.append(normalized(data[:, j], center))

    def solve(matrix, prior):
        margins = matrix @ prior
        # Leave confident, correctly signed examples at their existing scores.
        residual = target * np.maximum(0.0, 0.5 - target * margins)
        delta = np.linalg.solve(matrix @ matrix.T + penalty * np.eye(len(target)), residual)
        return prior + matrix.T @ delta

    if joint:
        parts = np.split(solve(np.hstack(designs), np.concatenate([w for _, w in views])), 3)
    else:
        parts = [solve(matrix, w) for matrix, (_, w) in zip(designs, views, strict=True)]
    if not np.isfinite(parts).all():
        raise ValueError("Non-finite projection")
    return tuple((center.copy(), w) for (center, _), w in zip(views, parts, strict=True))


def fit_reviews(features, labels, previous):
    """Fit only the non-attributed task and object checks. Never select an action."""
    import numpy as np

    x = np.asarray(features)
    if (len(previous) != 4 or x.ndim != 4 or x.shape[:3] != (len(labels), 4, 3)
            or set(labels) != {"power", "feature", "compound"} or not np.isfinite(x).all()):
        raise ValueError("Expected four complete review groups")
    for j, original in enumerate(previous):
        joint = j == 3
        withheld = "compound" if joint else "feature"
        keep = [i for i, label in enumerate(labels) if label != withheld]
        yield adjust(x[keep, j], [labels[i] for i in keep], original, joint=joint)


def disagreement_counts(features, labels, groups):
    """Report per-stage orientation errors, not end-to-end action accuracy."""
    from home_lamp_object_contrasts import functional
    from home_power_speech_probe import flags_reported, margins

    if len(groups) != 4 or len(features) != len(labels):
        raise ValueError("Expected aligned inputs")
    result = {"power": [0, 0, 0], "compound": 0, "feature": 0}
    for row, label in zip(features, labels, strict=True):
        if len(row) != 4 or label not in result:
            raise ValueError("Expected one known review row")
        task = any(flags_reported(margins(row[j], groups[j])) for j in range(3))
        obj = functional(margins(row[3], groups[3]))
        if label == "power":
            for j, missed in enumerate([task, obj, task or obj]):
                result[label][j] += int(missed)
        elif label == "compound":
            result[label] += int(not task)
        else:
            result[label] += int(not obj)
    return result
