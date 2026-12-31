"""Paired training on frozen, slot-based delay questions. Offline only."""

from __future__ import annotations

import re

import home_base_delay_scope as scope
import home_base_readout as ridge
import torch
from home_base_prepare import encoded, sha

VERSION = "home.delay.eligibility.v1"
FACES = {"binary": (0,), "purpose": (1,), "review": (2,), "dual": (0, 1)}


def contract(parent, training, face, contrast):
    if (
        type(face) is not str
        or face not in FACES
        or type(contrast) is not bool
        or any(type(pin) is not str or not re.fullmatch("[a-f0-9]{64}", pin) for pin in (parent, training))
    ):
        raise ValueError("invalid_eligibility_contract")
    return sha(encoded([VERSION, scope.signature(), parent, training, face, FACES[face], contrast]))


def matrix(hidden, face):
    """One row per utterance, selecting features in the frozen question order."""
    if (
        not isinstance(hidden, torch.Tensor)
        or hidden.ndim != 3
        or hidden.shape[1] != 3
        or type(face) is not str
        or face not in FACES
        or hidden.device.type != "cpu"
        or hidden.layout != torch.strided
        or not hidden.is_floating_point()
        or not 1 <= len(hidden) <= ridge.MAX_ROWS
        or not 1 <= hidden.shape[2] <= ridge.MAX_WIDTH // len(FACES[face])
        or not hidden.isfinite().all().item()
    ):
        raise ValueError("invalid_eligibility_batch")
    return torch.cat([hidden[:, i, :] for i in FACES[face]], dim=1).detach()


def _order(records, bindings):
    if len(records) != len(bindings) or not records:
        raise ValueError("wrong_pair_count")
    pairs = {}
    used = set()
    for i, (row, key) in enumerate(zip(records, bindings, strict=True)):
        if type(row) not in (tuple, list) or len(row) != 3:
            raise ValueError("invalid_scope_label")
        binding, pair, y = row
        if (
            type(binding) is not str
            or not re.fullmatch("[a-f0-9]{64}", binding)
            or key != binding
            or binding in used
            or type(pair) is not int
            or pair < 0
            or type(y) is not int
            or y not in (0, 1)
            or y in pairs.setdefault(pair, {})
        ):
            raise ValueError("invalid_scope_label")
        used.add(binding)
        pairs[pair][y] = i
    if any(set(p) != {0, 1} for p in pairs.values()):
        raise ValueError("incomplete_scope_pair")
    return [p[1] for p in pairs.values()], [p[0] for p in pairs.values()]


def train(hidden, records, bindings, *, parent, training, face, contrast):
    """Add opposite signed unit differences to emphasize what the words changed.

    Both members carry equal mass, so the original center and class balance
    are retained. The comparison never uses held-out vectors or labels.
    """
    pin = contract(parent, training, face, contrast)
    if len(records) * (2 if contrast else 1) > ridge.MAX_TRAIN or sha(encoded(records)) != training:
        raise ValueError("wrong_eligibility_training")
    pos, neg = _order(records, bindings)
    x = matrix(hidden, face).double()
    if len(x) != len(records):
        raise ValueError("wrong_eligibility_count")
    labels = [r[2] for r in records]
    if contrast:
        center = x.mean(0)
        unit = ridge._normalize(x, center)
        diff = unit[pos] - unit[neg]
        if (torch.linalg.vector_norm(diff, dim=1) <= 1e-12).any().item():
            raise ValueError("indistinguishable_scope_pair")
        x = torch.cat([x, center + diff, center - diff])
        labels.extend([1] * len(pos) + [0] * len(neg))
    return ridge.fit(x, labels, contract=pin)


def evaluate(model, hidden, *, parent, training, face, contrast):
    pin = contract(parent, training, face, contrast)
    return model.margins(matrix(hidden, face), contract=pin)
