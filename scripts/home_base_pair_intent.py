"""Joint reading of two lamp goals from one frozen 9B pass, offline only.

Rows follow the exact scope, first lamp, second lamp, purpose order of the
primary batch. The predictions refer to the order of mention, never to a
gateway index. They have no authority to replace an action or grant access.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from itertools import product

import home_base_readout as ridge
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.pair-intent.v1"
POWER = ("on", "off")
HOLD = "preserve"
TARGETS = frozenset(product((*POWER, HOLD), repeat=2)) - {(HOLD, HOLD)}
VIEWS = {
    "individual": {"act": (0, 3), "both": (0, 3), "first": (0, 3), "left": (1,), "right": (2,)},
    "paired": {"act": (0, 3), "both": (0, 3), "first": (1, 2), "left": (1, 2), "right": (1, 2)},
}


def _require(test):
    if not test:
        raise ValueError("invalid_pair_intent")


def _pin(digest):
    return type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) is not None


def contract(parent, training, view, field):
    _require(_pin(parent) and _pin(training) and type(view) is str and view in VIEWS)
    _require(type(field) is str and field in VIEWS[view])
    return sha(encoded([VERSION, parent, training, view, field, VIEWS[view][field], POWER, HOLD]))


def _check(rows, bindings, limit):
    _require(
        isinstance(rows, torch.Tensor)
        and rows.layout == torch.strided
        and rows.device.type == "cpu"
        and rows.ndim == 3
        and rows.size(1) == 4
        and 1 <= rows.size(2) <= ridge.MAX_WIDTH // 2
        and rows.is_floating_point()
        and 1 <= len(rows) <= limit
        and type(bindings) in (list, tuple)
        and len(rows) == len(bindings)
        and all(_pin(b) for b in bindings)
        and len(set(bindings)) == len(rows)
        and rows.isfinite().all().item()
    )


def _matrix(rows, columns):
    return torch.cat([rows[:, i] for i in columns], dim=1).detach()


def _answers(target):
    """No direction supervision for withdrawn lamps or non-operational utterances."""
    if target is None:
        return {"act": False}
    _require(type(target) is list and len(target) == 2 and all(type(op) is str for op in target))
    left, right = target
    _require((left, right) in TARGETS)
    answers = {"act": True, "both": HOLD not in target}
    if HOLD in target:
        answers["first"] = left != HOLD
    for name, op in (("left", left), ("right", right)):
        if op != HOLD:
            answers[name] = op == "on"
    return answers


def fit(rows, bindings, records, *, parent, training, view):
    """Fit conditional, centered ridge heads. A record binds a batch digest to a target."""
    _check(rows, bindings, ridge.MAX_TRAIN)
    _require(type(records) is list and len(records) == len(bindings) and sha(encoded(records)) == training)
    contract(parent, training, view, "act")
    labels = []
    for i, row in enumerate(records):
        _require(type(row) is list and len(row) == 3 and type(row[0]) is int)
        _require(row[0] == i and row[1] == bindings[i])
        labels.append(_answers(row[2]))

    models = {}
    for field, columns in VIEWS[view].items():
        samples = [i for i, label in enumerate(labels) if field in label]
        y = [int(labels[i][field]) for i in samples]
        _require(set(y) == {0, 1})
        model = ridge.fit(
            _matrix(rows[samples], columns), y, contract=contract(parent, training, view, field)
        )
        # Center the decision at the mean training prediction of this question.
        # Ridge uses targets {-1, 1} and fits an unpenalized intercept.
        models[field] = replace(model, intercept=model.intercept - (2 * sum(y) / len(y) - 1))
    return models


@dataclass(frozen=True, repr=False)
class Prediction:
    binding: str
    act: float
    both: float
    first: float
    left: float
    right: float

    def __post_init__(self):
        _require(_pin(self.binding))
        _require(all(type(v) is float and math.isfinite(v) for v in self.scores))

    @property
    def scores(self):
        return self.act, self.both, self.first, self.left, self.right

    @property
    def targets(self):
        """Require a unique outcome for each question used by this prediction."""
        if self.act <= 0 or self.both == 0 or (self.both < 0 and self.first == 0):
            return None
        change_left = self.both > 0 or self.first > 0
        change_right = self.both > 0 or self.first < 0
        if (change_left and self.left == 0) or (change_right and self.right == 0):
            return None
        left = "on" if self.left > 0 else "off"
        right = "on" if self.right > 0 else "off"
        return (left if change_left else HOLD, right if change_right else HOLD)


def evaluate(models, rows, bindings, *, parent, training, view):
    _check(rows, bindings, ridge.MAX_ROWS)
    contract(parent, training, view, "act")
    _require(type(models) is dict and set(models) == set(VIEWS[view]))
    values = {}
    for field, columns in VIEWS[view].items():
        head = models[field]
        _require(type(head) is ridge.Readout)
        values[field] = head.margins(_matrix(rows, columns), contract(parent, training, view, field))
    return [
        Prediction(pin, **{field: margins[i] for field, margins in values.items()})
        for i, pin in enumerate(bindings)
    ]
