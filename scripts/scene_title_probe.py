"""Offline five-way speech act model on the frozen scene intent features.

This module only compares predictions. No device action or site policy is
created here. A positive result means a title is worth checking, nothing more.
"""

import numpy as np

CLASSES = ("train_now", "train_stop", "train_ask", "train_later", "train_different")


def _features(rows):
    x = np.asarray(rows, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:3] != (3, 5) or not len(x) or not x.shape[-1] or not np.isfinite(x).all():
        raise ValueError("Expected finite title context measurements")
    return x


def _view(rows, center):
    if rows.shape[1:] != center.shape:
        raise ValueError("Feature shape mismatch")
    x = rows - center
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm <= 1e-9) or not np.isfinite(norm).all():
        raise ValueError("Invalid centered representation")
    return (x / norm).reshape(len(x), 3, -1)


def fit(training, labels):
    """Fit three ridge projections, with a separate signed command target."""
    x = _features(training)
    if len(x) != len(labels) or set(labels) != set(CLASSES):
        raise ValueError("Missing or unexpected class")
    center = x.mean(axis=0)
    v = _view(x, center)
    y = np.array([[float(k == label) for k in CLASSES] + [1 if label == CLASSES[0] else -1]
                  for label in labels], dtype=np.float64)
    weights = []
    for index in range(3):
        view = np.ascontiguousarray(v[:, index])
        kernel = (view @ view.T).astype(np.float64) / 5
        coefficients = np.linalg.solve(kernel + np.eye(len(x)) * 0.05, y)
        weights.append(view.T @ coefficients / 5)
    weights = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid fitted title weights")
    return center, weights


def predict(rows, model):
    center, weights = model
    x = _view(_features(rows), center)
    if weights.shape != (3, x.shape[2], len(CLASSES) + 1):
        raise ValueError("Incorrect title weights")
    scores = np.stack([x[:, i] @ weights[i] for i in range(3)], axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid title scores")
    return scores


def agree(scores):
    """Positive only when both outputs from every layer agree strictly."""
    if (scores.ndim != 3 or scores.shape[1:] != (3, 6) or not np.isfinite(scores).all()):
        raise ValueError("Expected complete scores")
    return ((scores[:, :, 0] > scores[:, :, 1:5].max(axis=-1)) & (scores[:, :, 5] > 0)).all(axis=1)
