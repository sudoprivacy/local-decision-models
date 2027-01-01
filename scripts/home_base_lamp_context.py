"""Offline contrasts for non-absolute values and ordered lamp requirements.

Reuse the same language-model features and the exact same per-device heads.
The two new negative classes identify requests that a final-state plan cannot
express. They cannot choose a value, dispatch a plan, or schedule anything.
"""

from __future__ import annotations

import torch
from home_base_lamp_mention_train import _validated_keys
from home_base_lamp_turn import KINDS, Turn, _fit, _labels, _mean

CONTEXTS = (*KINDS, "relative", "order")


def _check(families, labels):
    keys = _validated_keys(families, len(labels))
    grouped = {key: [] for key in keys}
    for key, label in zip(families, labels.tolist(), strict=True):
        grouped[key].append(label)
    allowed = {(0, 1, 2, 3), (0, 1, 2, 4), (0, 1, 4, 5), (0, 2, 4, 5)}
    for group in grouped.values():
        if len(group) != 8 or tuple(sorted(group[:4])) not in allowed or group[:4] != group[4:]:
            raise ValueError("incomplete_context_family")
    return keys


def fit(
    original,
    original_labels,
    extra,
    extra_labels,
    previous,
    previous_now,
    *,
    families,
    older_groups,
    test_groups,
):
    """Class order is stable. Both clause orders of each family stay together."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_thread_required")
    x, y, z = (_mean(rows) for rows in (original, extra, previous))
    if len({x.shape[1], y.shape[1], z.shape[1]}) != 1:
        raise ValueError("incompatible_turn_features")
    _labels(original_labels, len(x), len(KINDS))
    _labels(previous_now, len(z), 2)
    if not isinstance(extra_labels, torch.Tensor):
        raise ValueError("invalid_purpose_labels")
    if (
        extra_labels.shape != (len(y),)
        or extra_labels.dtype != torch.long
        or extra_labels.device.type != "cpu"
        or extra_labels.layout != torch.strided
        or set(extra_labels.tolist()) != {0, 1, 2, 4, 5}
    ):
        raise ValueError("invalid_purpose_labels")
    labels = torch.cat([original_labels, extra_labels])
    keys = _check(families, labels)
    old = _validated_keys(older_groups, len(z))
    if keys & old or (keys | old) & _validated_keys(test_groups):
        raise ValueError("family_overlap")
    return Turn(
        _fit(torch.cat([x, y]), labels, len(CONTEXTS)),
        _fit(torch.cat([x, y, z]), torch.cat([(labels == 0).long(), previous_now]), 2),
    )
