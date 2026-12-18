"""Offline updates to frozen linear task views. No inference or control entry point."""

from home_power_purpose_probe import normalized


def fit_residual(anchors, added, labels, prior):
    """Fit the new examples in the orthogonal complement of the old training features.

    Keep the original centering and all original training margins. Held-out data
    must still be replayed because this does not constrain unseen requests.
    """
    import numpy as np

    base, extra = (np.asarray(v, dtype=np.float64) for v in (anchors, added))
    if (base.ndim != 3 or base.shape[1] != 3 or not len(base) or not base.shape[2]
            or extra.shape != (len(labels), *base.shape[1:]) or len(prior) != 3
            or set(labels) != {"uniform", "other"} or labels.count("uniform") != labels.count("other")
            or not np.isfinite(base).all() or not np.isfinite(extra).all()):
        raise ValueError("Expected three task views and balanced new samples")
    target = np.array([-1.0 if c == "uniform" else 1.0 for c in labels])
    result = []
    for j, (center, weight) in enumerate(prior):
        if (center.shape != (base.shape[2],) or weight.shape != center.shape
                or not np.isfinite(center).all() or not np.isfinite(weight).all()):
            raise ValueError("Invalid previous task view")
        x = normalized(base[:, j], center)
        z = normalized(extra[:, j], center)
        # Centering can make the anchor rows dependent. Project onto their
        # numerical row space, not onto an arbitrary completion of a QR basis.
        values, vectors = np.linalg.eigh(x @ x.T)
        keep = values > np.finfo(np.float64).eps * max(x.shape) * values[-1]
        basis = (vectors[:, keep].T @ x) / np.sqrt(values[keep, None])
        residual = z - (z @ basis.T) @ basis
        correction = residual.T @ np.linalg.solve(
            residual @ residual.T + 0.1 * np.eye(len(labels)), target - z @ weight
        )
        updated = weight + correction
        if not np.isfinite(updated).all() or np.max(np.abs(x @ correction)) > 1e-7:
            raise ValueError("Anchor preservation failed")
        result.append((center.copy(), updated))
    return tuple(result)
