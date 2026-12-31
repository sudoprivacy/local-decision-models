"""Fit small CPU readouts on frozen 9B reference features, offline only.

The heads learn the request's semantics independently of the pending jobs.
They cannot supply an identity, pick a device or cancel anything.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import home_base_cancel_reference as reference
import home_base_readout as ridge
import torch
from home_base_cancel import Task
from home_base_prepare import encoded, sha

VERSION = "home.cancel.reference.readout.v1"
FACES = {"cancel": (0, 4), "specified": (2, 3), "on": (3,)}
KINDS = ("reject", "none", "on", "off")


def _check(ok):
    if not ok:
        raise ValueError("invalid_cancellation_readout")


def _digest(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}", s) is not None


def contract(parent, training, head):
    _check(_digest(parent) and _digest(training) and type(head) is str and head in FACES)
    template = reference.batch("原话", (Task("甲灯", True, 1),))
    return sha(encoded([VERSION, parent, training, template, KINDS, head, FACES[head]]))


def _matrix(hidden, head):
    _check(
        isinstance(hidden, torch.Tensor)
        and hidden.ndim == 3
        and hidden.device.type == "cpu"
        and hidden.layout == torch.strided
        and hidden.is_floating_point()
        and 1 <= len(hidden) <= ridge.MAX_ROWS
        and hidden.size(1) == 5
        and 1 <= hidden.size(2) <= ridge.MAX_WIDTH // 2
        and hidden.isfinite().all().item()
    )
    return torch.cat([hidden[:, i, :] for i in FACES[head]], dim=1).detach()


def fit(hidden, labels, bindings, *, parent, training):
    """One annotation per independent utterance. Reject duplicate or reordered rows."""
    _check(type(labels) is list and 1 <= len(labels) <= ridge.MAX_TRAIN and sha(encoded(labels)) == training)
    _check(type(bindings) in (list, tuple) and len(bindings) == len(labels))
    kinds = []
    for i, record in enumerate(labels):
        _check(type(record) is list and len(record) == 3)
        idx, digest, kind = record
        _check(type(idx) is int and idx == i and _digest(digest) and digest == bindings[i] and kind in KINDS)
        kinds.append(kind)
    _check(len(set(bindings)) == len(bindings) and set(kinds) == set(KINDS))
    heads = {}
    for head in FACES:
        pin = contract(parent, training, head)
        rows = _matrix(hidden, head)
        _check(len(rows) == len(kinds))
        if head == "cancel":
            keep = list(range(len(kinds)))
            yes = ("none", "on", "off")
        elif head == "specified":
            keep = [i for i, k in enumerate(kinds) if k != "reject"]
            yes = ("on", "off")
        else:
            keep = [i for i, k in enumerate(kinds) if k in ("on", "off")]
            yes = ("on",)
        heads[head] = ridge.fit(rows[keep], [int(kinds[i] in yes) for i in keep], contract=pin)
    return heads


@dataclass(frozen=True, repr=False)
class Review:
    binding: str
    cancel: float
    specified: float
    on: float

    def __post_init__(self):
        _check(
            _digest(self.binding)
            and all(type(x) is float and math.isfinite(x) for x in (self.cancel, self.specified, self.on))
        )

    @property
    def direction(self):
        if self.cancel <= 0 or self.specified == 0:
            return None
        if self.specified < 0:
            return "none"
        if self.on == 0:
            return None
        return "on" if self.on > 0 else "off"


def evaluate(models, hidden, bindings, *, parent, training):
    _check(type(models) is dict and set(models) == set(FACES))
    margins = {}
    for head in FACES:
        m = models[head]
        _check(type(m) is ridge.Readout)
        margins[head] = m.margins(_matrix(hidden, head), contract(parent, training, head))
    return [
        Review(b, c, s, p)
        for b, c, s, p in zip(bindings, margins["cancel"], margins["specified"], margins["on"], strict=True)
    ]
