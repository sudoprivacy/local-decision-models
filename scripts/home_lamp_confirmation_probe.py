"""Offline confirmation probes. No device client, authorization or action dispatch."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np


def _unit(x, center):
    y = np.asarray(x, dtype=np.float64) - center
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 1e-9).any():
        raise ValueError("Invalid confirmation input")
    return y / norm


def _targets(y, view):
    labels = np.asarray(y)
    if labels.ndim != 1 or set(labels) != {"on", "other", "swapped"}:
        raise ValueError("Invalid confirmation labels")
    if view == 2:  # Only the utterance is available here. Cannot identify a swapped target.
        return np.column_stack((labels != "other", labels == "other")).astype(float)
    return np.column_stack((labels == "on", labels == "other", labels == "swapped")).astype(float)


def train(values, labels):
    """Use a separate head per layer, option ordering and presentation."""
    if values.shape != (len(labels), 2, 3, 3, 4096):
        raise ValueError("Invalid feature layout")
    heads = {}
    for layer in range(3):
        for view in range(3):
            target = _targets(labels, view)
            weights = (target @ target.sum(axis=0)) * target.shape[1] / len(labels)
            for order in range(2):
                key = f"{layer}{view}{order}"
                data = np.asarray(values[:, order, layer, view], dtype=np.float64)
                center = data.mean(axis=0)
                x = _unit(data, center)
                gram = x @ x.T
                params = np.linalg.solve(gram + 0.1 * np.diag(weights), target)
                heads["c" + key] = center
                heads["w" + key] = x.T @ params
    return heads


def load_confirmation(path, digest):
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Wrong lamp confirmation artifact")
    with np.load(BytesIO(payload), allow_pickle=False) as inputs:
        result = dict(inputs)
    if len(result) != 36:
        raise ValueError("Incomplete lamp confirmation")
    for layer in range(3):
        for view in range(3):
            for order in range(2):
                key = f"{layer}{view}{order}"
                for k, shape in (("c", (4096,)), ("w", (4096, 2 if view == 2 else 3))):
                    arr = result.get(k + key)
                    if (not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or arr.shape != shape
                            or not np.isfinite(arr).all()):
                        raise ValueError("Invalid lamp confirmation artifact")
    return result


def votes(values, heads):
    """A vote needs a strict first-place prediction for the selected lamp."""
    if values.ndim != 5 or values.shape[1:] != (2, 3, 3, 4096) or not len(values):
        raise ValueError("Invalid feature layout")
    yes = np.zeros(values.shape[:-1], dtype=bool)
    for layer in range(3):
        for view in range(3):
            for order in range(2):
                key = f"{layer}{view}{order}"
                data = _unit(values[:, order, layer, view], heads["c" + key])
                scores = data @ heads["w" + key]
                if not np.isfinite(scores).all():
                    raise ValueError("Invalid confirmation scores")
                yes[:, order, layer, view] = scores[:, 0] > scores[:, 1:].max(axis=1)
    return yes


def agree(picks):
    """Require two layers for every view, separately in each order."""
    if picks.ndim != 4 or picks.shape[1:] != (2, 3, 3) or picks.dtype != np.bool_:
        raise ValueError("Invalid votes")
    return (picks.sum(axis=2) >= 2).all(axis=2)
