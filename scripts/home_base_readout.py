"""Offline linear readout on frozen whole-request features. No control capability.

Training and inference are separate and bound to the same feature contract.
A negative result can only discard a write proposal, never supply one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ldm.home_base import Decision

MAX_TRAIN = 2048
MAX_ROWS = 4096
MAX_WIDTH = 8192


def _matrix(features, limit, width=None):
    if (
        not isinstance(features, torch.Tensor)
        or features.ndim != 2
        or features.layout != torch.strided
        or features.device.type != "cpu"
        or not features.is_floating_point()
        or not 1 <= features.shape[0] <= limit
        or not 1 <= features.shape[1] <= MAX_WIDTH
        or (width is not None and features.shape[1] != width)
        or not features.isfinite().all().item()
    ):
        raise ValueError("invalid_features")
    return features.detach().double()


def _normalize(rows, center):
    shifted = rows - center
    lengths = torch.linalg.vector_norm(shifted, dim=1, keepdim=True)
    if not torch.isfinite(lengths).all().item() or (lengths <= 1e-12).any().item():
        raise ValueError("degenerate_features")
    return shifted / lengths


@dataclass(frozen=True, repr=False)
class Readout:
    center: torch.Tensor
    weight: torch.Tensor
    intercept: float
    contract: str

    def margins(self, features, contract):
        if contract != self.contract:
            raise ValueError("wrong_feature_contract")
        rows = _matrix(features, MAX_ROWS, width=len(self.center))
        result = _normalize(rows, self.center) @ self.weight + self.intercept
        if not torch.isfinite(result).all().item():
            raise ValueError("invalid_margins")
        return result.tolist()


def fit(features, labels, *, contract):
    """Fit a unit-penalty ridge classifier using only the supplied training split."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    rows = _matrix(features, MAX_TRAIN)
    if (
        type(contract) is not str
        or len(contract) != 64
        or any(c not in "0123456789abcdef" for c in contract)
        or type(labels) not in (list, tuple)
        or len(labels) != len(rows)
        or any(type(label) is not int or label not in (0, 1) for label in labels)
        or set(labels) != {0, 1}
    ):
        raise ValueError("invalid_training_contract")
    center = rows.mean(dim=0)
    unit = _normalize(rows, center)
    mean = unit.mean(dim=0)
    x = unit - mean
    y = torch.tensor(labels, dtype=torch.float64) * 2 - 1
    # Dual form bounds the solve by the number of training requests.
    gram = x @ x.T
    gram.diagonal().add_(1.0)
    weight = x.T @ torch.linalg.solve(gram, y - y.mean())
    intercept = float(y.mean() - mean @ weight)
    if not torch.isfinite(weight).all().item() or not math.isfinite(intercept):
        raise ValueError("invalid_fit")
    return Readout(center, weight, intercept, contract)


def reviewed(proposal, margin):
    if not isinstance(proposal, Decision) or type(margin) not in (int, float) or not math.isfinite(margin):
        raise ValueError("invalid_proposal")
    if proposal.route == "write" and margin <= 0:
        return Decision("stop")
    return proposal
