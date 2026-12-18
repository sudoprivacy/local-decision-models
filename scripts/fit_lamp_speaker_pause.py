"""Train and compare frozen, three-view withdrawal classifiers without dispatch."""

from collections import Counter

import numpy as np
from fit_lamp_pause_reviews import examples
from home_lamp_speaker_pause import splits
from home_power_purpose_probe import normalized
from home_spoken_pause_probe import fit


def _pack(views):
    return tuple(np.stack(items) for items in zip(*views, strict=True))


def anchored(x, labels, parent, *, margin=0.25):
    """Keep the old center and penalize movement on already-correct speech."""
    points = np.asarray(x, dtype=np.float64)
    centers, weights = parent
    width = points.shape[-1] if points.ndim else 0
    if (points.shape != (len(labels), 3, width) or not width or not np.isfinite(points).all()
            or not np.isfinite(margin) or margin <= 0 or len(labels) < 2
            or Counter(labels) != {"operate": len(labels) // 2, "pause": len(labels) // 2}):
        raise ValueError("Expected finite paired observations with three views")
    if any(v.shape != (3, width) or not np.isfinite(v).all() for v in parent):
        raise ValueError("Parent and new observations do not match")
    direction = np.array([1.0 if label == "pause" else -1.0 for label in labels])
    updated = []
    for view, c, w in zip(points.transpose(1, 0, 2), centers, weights, strict=True):
        design = normalized(view, c)
        # Fit only the margin deficit. Zero residuals penalize drift on other rows.
        delta = direction * np.maximum(margin - direction * (design @ w), 0.0)
        correction = np.linalg.solve(design @ design.T + 0.1 * np.eye(len(labels)), delta)
        updated.append(w + design.T @ correction)
    if not np.isfinite(updated).all():
        raise ValueError("Non-finite projection")
    return centers.copy(), np.stack(updated)


def models(names, original, new, historical_texts):
    """Input order matches R859 and the expanded paired speaker capture."""
    legacy = examples(names)
    additional, held = splits([t for _, _, t in legacy] + list(historical_texts))
    if (original.shape != (len(legacy), 3, 4096) or new.shape != (len(additional) + len(held), 3, 4096)
            or not np.isfinite(original).all() or not np.isfinite(new).all()):
        raise ValueError("Incomplete input groups")
    train = [i for i, (side, _, _) in enumerate(legacy) if side in ("base", "add")]
    if train != list(range(960)) or len(additional) != 288 or len(held) != 96:
        raise ValueError("Unexpected training population")
    labels = [legacy[i][1] for i in train] + [role for role, _ in additional]
    x = np.concatenate([original[train], new[:len(additional)]])
    parent = _pack(fit(x[:768], labels[:768]))
    return parent, _pack(fit(x, labels)), anchored(x, labels, parent)
