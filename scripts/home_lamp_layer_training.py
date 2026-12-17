"""Rebuild the lamp review artifact using synthetic training representations only."""

from hashlib import sha256

import numpy as np


def fit_review(features, labels):
    return _fit(features, labels, ("all", "except", "only"))


def fit_pair_roles(features, labels):
    """The two registered names are ordered by their appearance in the request."""
    return _fit(features, labels, ("first", "second", "both"))


def fit_references(features, labels):
    from home_lamp_reference_review import FIELDS, KINDS
    return _fit(features, labels, KINDS, operations=FIELDS)


def _fit(features, labels, roles, *, operations=("on", "off")):
    """Read layers 16, 24 and final, each in final-token, last-word, pooled order."""
    labels = list(labels)
    if features.shape != (len(labels), 3, 3, 4096):
        raise ValueError("Expected three training layers with three views per row")
    expected = {(g, d) for g in roles for d in operations} | {("hold", "hold")}
    if set(labels) != expected:
        raise ValueError("Incomplete or unexpected joint classes")
    targets = ([g for g, d in labels], [d for g, d in labels], [g + "/" + d for g, d in labels])
    result = {}
    for layer in (1, 2, 3):
        for view in (0, 1, 2):
            values = features[:, layer - 1, view].astype(np.float64)
            center = values.mean(axis=0)
            x = values - center
            norm = np.linalg.norm(x, axis=1, keepdims=True)
            if np.any(norm <= 1e-9) or not np.isfinite(norm).all():
                raise ValueError("Invalid training representation")
            x /= norm
            gram = x @ x.T
            result[f"c{layer}{view}"] = center
            for group, items in enumerate(targets):
                names, idx = np.unique(items, return_inverse=True)
                y = np.eye(len(names))[idx]
                weight = y.sum(axis=0)[idx] * len(names) / len(idx)
                coef = x.T @ np.linalg.solve(gram + 0.1 * np.diag(weight), y)
                if not np.isfinite(coef).all():
                    raise ValueError("Invalid lamp review fit")
                result[f"n{group}"] = names
                result[f"w{layer}{view}{group}"] = coef
    return result


def save_review(path, model):
    with path.open("xb") as out:
        np.savez(out, **model)
    return sha256(path.read_bytes()).hexdigest()
