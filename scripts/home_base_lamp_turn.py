"""Sentence purpose and paired-lamp roles in one offline 9B batch.

The four-way decision learns from matched turns. A separate binary check
also sees ambiguous and incomplete requests from the older role corpus.
They can withhold a plan, never add a device or grant a write.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from home_base_lamp_mention_train import _features, _ridge, _validated_keys
from home_base_readout import _normalize

KINDS = ("now", "later", "discussion", "scope")


def _mean(values):
    return _features(values).reshape(len(values), 4, -1).mean(dim=1)


def _labels(y, n, classes):
    if (
        not isinstance(y, torch.Tensor)
        or y.device.type != "cpu"
        or y.layout != torch.strided
        or y.shape != (n,)
        or y.dtype != torch.long
        or set(y.tolist()) != set(range(classes))
    ):
        raise ValueError("invalid_purpose_labels")


def _choose(rows, head):
    center, weight, bias = head
    if center.shape != rows.shape[1:]:
        raise ValueError("incompatible_turn_features")
    scores = _normalize(rows, center) @ weight + bias
    if not torch.isfinite(scores).all().item():
        raise ValueError("nonfinite_purpose")
    peak = scores.max(dim=1, keepdim=True).values
    tied = (scores == peak).sum(dim=1) != 1
    return scores.argmax(dim=1).masked_fill(tied, -1)


@dataclass(frozen=True, repr=False)
class Turn:
    purpose: tuple
    immediate: tuple

    def predict(self, values):
        rows = _mean(values)
        purpose = _choose(rows, self.purpose)
        binary = _choose(rows, self.immediate)
        # Later is not a booking. Downstream scheduling remains separate.
        return purpose, binary, (purpose == 0) & (binary == 1)


def _fit(rows, y, classes):
    center = rows.mean(dim=0)
    return (center, *_ridge(_normalize(rows, center), y, classes))


def fit(matched, labels, previous, previous_now, *, families, older_groups, test_groups):
    """Each family contains the same goals in all four contexts and both orders."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_thread_required")
    a, b = _mean(matched), _mean(previous)
    _labels(labels, len(a), 4)
    _labels(previous_now, len(b), 2)
    if a.shape[1] != b.shape[1]:
        raise ValueError("incompatible_turn_features")
    keys = _validated_keys(families, len(a))
    old = _validated_keys(older_groups, len(b))
    held = _validated_keys(test_groups)
    if keys & old or (keys | old) & held:
        raise ValueError("family_overlap")
    for key in keys:
        positions = [i for i, item in enumerate(families) if item == key]
        if sorted(labels[positions].tolist()) != [0, 0, 1, 1, 2, 2, 3, 3]:
            raise ValueError("incomplete_purpose_family")
    return Turn(
        _fit(a, labels, 4),
        _fit(torch.cat([a, b]), torch.cat([(labels == 0).long(), previous_now]), 2),
    )
