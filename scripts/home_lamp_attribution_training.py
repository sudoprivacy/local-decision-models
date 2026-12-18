"""Train the optional context and task views from frozen 9B features, without device access."""

from home_power_purpose_probe import normalized
from home_power_speech_probe import fit as fit_binary


def fit_context(ordinary, attributed):
    """One vote per view about the speech context, independent of on/off or speaker intent.

    Both collections must include positive and negative task examples. Each collection
    contributes equal total weight. A positive context score chooses another task
    classifier, never an action.
    """
    import numpy as np

    a, b = np.asarray(ordinary), np.asarray(attributed)
    if (a.ndim != 3 or b.ndim != 3 or not len(a) or not len(b) or a.shape[1:] != b.shape[1:]
            or a.shape[1] != 3 or not a.shape[2] or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected two nonempty collections of three finite feature views")
    mass = np.r_[np.full(len(a), len(b) / len(a)), np.ones(len(b))]
    roles = np.r_[-np.ones(len(a)), np.ones(len(b))]
    params = []
    for j in range(3):
        p = np.concatenate([a[:, j], b[:, j]]).astype(float)
        center = np.average(p, axis=0, weights=mass)
        q = normalized(p, center) * np.sqrt(mass)[:, None]
        w = q.T @ np.linalg.solve(q @ q.T + 0.1 * np.eye(len(q)), roles * np.sqrt(mass))
        params.append((center, w))
    return tuple(params)


def fit_bundle(ordinary, ordinary_labels, attributed, attributed_labels):
    """Return context then task projections, each ordered by layer 16, 24, final and view."""
    import numpy as np

    subsets = []
    for data, labels in ((ordinary, ordinary_labels), (attributed, attributed_labels)):
        a = np.asarray(data)
        labels = list(labels)
        if (a.ndim != 4 or a.shape[:3] != (len(labels), 3, 3)
                or set(labels) != {"uniform", "other"} or labels.count("uniform") != labels.count("other")):
            raise ValueError("Expected balanced task labels on each three-layer collection")
        subsets.append((a, ["direct" if v == "uniform" else "relay" for v in labels]))
    (base, before), (added, extra) = subsets
    contexts, tasks = [], []
    for i in range(3):
        x, z = base[:, i], added[:, i]
        contexts.extend(fit_context(x, z))
        tasks.extend(fit_binary(np.concatenate((x, z)), before + extra))
    return tuple(contexts + tasks)
