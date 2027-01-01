"""Fit two offline probes for a fixed 9B, with no inference or actuator service.

Fit target membership on every lamp. Learn the meaning of a reference only
from actually mentioned lamps. For comparison train a flat six-class probe
on the same rows. No labels are needed in predict(), including for centering.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from home_base_lamp_mentions import ROLES
from home_base_readout import MAX_ROWS, _matrix, _normalize

MAX_TURNS = 768


def _features(values, width=None):
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 3
        or values.shape[1] != 4
        or values.layout != torch.strided
        or len(values) > MAX_TURNS
    ):
        raise ValueError("invalid_turn_features")
    return _matrix(values.flatten(0, 1), MAX_ROWS, width)


def _design(rows, center):
    # Use both the same-lamp difference across utterances and the difference
    # from the other candidates in this utterance, without using their names.
    ordinary = _normalize(rows, center)
    grouped = rows.reshape(-1, 4, rows.shape[1])
    relative = (grouped - grouped.mean(dim=1, keepdim=True)).flatten(0, 1)
    return torch.cat((ordinary, _normalize(relative, torch.zeros_like(center))), dim=1)


def _validated_keys(keys, size=None):
    if (
        type(keys) is not tuple
        or not keys
        or (size is not None and len(keys) != size)
        or any(type(key) is not str or not key.strip() for key in keys)
    ):
        raise ValueError("invalid_groups")
    return set(keys)


def _ridge(design, labels, classes):
    # A fixed regularizer for all heads. Sample-space solve bounds memory.
    y = torch.nn.functional.one_hot(labels, classes).to(design)
    bias = y.mean(dim=0)
    gram = design @ design.T
    gram.diagonal().add_(0.1)
    coef = torch.cholesky_solve(y - bias, torch.linalg.cholesky(gram))
    return design.T @ coef, bias


@dataclass(frozen=True, repr=False)
class Readouts:
    center: torch.Tensor
    membership: tuple
    purpose: tuple
    joint: tuple

    def predict(self, values):
        rows = _features(values, len(self.center))
        x = _design(rows, self.center)

        def vote(head):
            logits = x @ head[0] + head[1]
            if not torch.isfinite(logits).all().item():
                raise ValueError("invalid_readout")
            return logits.argmax(dim=1).reshape(-1, 4)

        named = vote(self.membership)
        roles = vote(self.purpose) + 1
        return {"joint": vote(self.joint), "named": named, "purpose": roles, "split": named * roles}


def fit(values, labels, *, training_groups, test_groups):
    """Group the private fixtures by masked wording, including reverse order."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_thread_required")
    rows = _features(values)
    if _validated_keys(training_groups, len(values)) & _validated_keys(test_groups):
        raise ValueError("overlap")
    if (
        not isinstance(labels, torch.Tensor)
        or labels.device.type != "cpu"
        or labels.layout != torch.strided
        or labels.shape != values.shape[:2]
        or labels.dtype != torch.long
        or set(labels.flatten().tolist()) != set(range(len(ROLES)))
    ):
        raise ValueError("invalid_role_labels")
    target = labels.flatten()
    mask = target != 0
    center = rows.mean(dim=0)
    x = _design(rows, center)
    return Readouts(
        center,
        _ridge(x, mask.long(), 2),
        _ridge(x[mask], target[mask] - 1, len(ROLES) - 1),
        _ridge(x, target, len(ROLES)),
    )
