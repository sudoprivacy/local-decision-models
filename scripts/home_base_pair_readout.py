"""Compare two offline veto readouts on the same frozen whole-request features.

Rows are grouped by contrast pair, with one positive and one negative in
either order. Inference always uses just one row per request. A readout
can only withhold an existing proposal, never infer an action or grant it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import home_base_readout as linear
import torch

VERSION = "home.frozen.paired.v1"
FOLDS = 5
MAX_PAIRS = 384


@dataclass(frozen=True, repr=False)
class Comparison:
    ordinary: linear.Readout
    paired: linear.Readout
    ordinary_floor: float
    paired_floor: float

    def models(self):
        """Expose both raw and cross-fitted variants, without choosing on test rows."""
        return {
            "ordinary": self.ordinary,
            "ordinary_calibrated": _shift(self.ordinary, self.ordinary_floor),
            "paired": self.paired,
            "paired_calibrated": _shift(self.paired, self.paired_floor),
        }


def _shift(model, floor):
    if not isfinite(floor) or floor > 0:
        raise ValueError("invalid_training_floor")
    return replace(model, intercept=model.intercept - floor)


def _paired(features, labels, contract):
    center = features.mean(dim=0)
    unit = linear._normalize(features, center)
    mean = unit.mean(dim=0)
    y = labels.to(torch.float64) * 2 - 1
    # The mean of y is zero in each pair. Pair differences cancel the free
    # intercept. Add their squared residuals with the same unit weight.
    x = torch.cat((unit - mean, unit[::2] - unit[1::2]))
    target = torch.cat((y, y[::2] - y[1::2]))
    gram = x @ x.T
    gram.diagonal().add_(1)
    weight = x.T @ torch.linalg.solve(gram, target)
    bias = -float(mean @ weight)
    if not torch.isfinite(weight).all().item() or not isfinite(bias):
        raise ValueError("invalid_pair_fit")
    return linear.Readout(center, weight, bias, contract)


def _both(x, y, contract):
    return linear.fit(x, y.tolist(), contract=contract), _paired(x, y, contract)


def fit(features, labels, *, contract):
    """Fit on the training split only. Each pair occupies two adjacent rows.

    The calibration floor is at most zero and uses only positive training
    rows scored by a model that has seen neither side of their pair. This
    does not estimate performance on held-out rooms or unseen paraphrases.
    """
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    x = linear._matrix(features, 2 * MAX_PAIRS)
    if (
        len(x) < 2 * FOLDS
        or len(x) % 2
        or type(labels) not in (tuple, list)
        or len(labels) != len(x)
        or any(type(v) is not int or v not in (0, 1) for v in labels)
        or any(a == b for a, b in zip(labels[::2], labels[1::2], strict=True))
    ):
        raise ValueError("expected_opposite_pairs")
    y = torch.tensor(labels, device="cpu", dtype=torch.int64)
    folds = torch.arange(len(y), device="cpu") // 2 % FOLDS
    floors = [0.0, 0.0]
    for fold in range(FOLDS):
        train = folds != fold
        held = (~train) & (y == 1)
        for i, model in enumerate(_both(x[train], y[train], contract)):
            floors[i] = min(floors[i], min(model.margins(x[held], contract)))
    return Comparison(*_both(x, y, contract), *floors)
