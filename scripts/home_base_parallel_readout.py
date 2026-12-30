"""Offline classifier for one routing feature and two same-batch lamp features.

The shared target head only sees active training rows. At inference the two
features are always scored; an abstention cannot turn into a singleton action.
"""

from dataclasses import dataclass

import home_base_pair_parallel as pair
import home_base_readout as linear
import torch

VERSION = "home.offline.parallel-readout.v1"
GOALS = pair.STATES[:3]


def _inputs(values, limit):
    if (
        not isinstance(values, torch.Tensor)
        or values.layout != torch.strided
        or values.device.type != "cpu"
        or not values.is_floating_point()
        or values.ndim != 3
        or values.size(1) != 3
        or not 1 <= values.size(0) <= limit
        or not 1 <= values.size(2) <= linear.MAX_WIDTH
        or not values.isfinite().all()
    ):
        raise ValueError("invalid_parallel_features")
    return values.detach().double()


def _pin(contract):
    if type(contract) is not str or len(contract) != 64 or any(c not in "0123456789abcdef" for c in contract):
        raise ValueError("invalid_parallel_contract")
    return contract


@dataclass(frozen=True, repr=False)
class Head:
    center: torch.Tensor
    weight: torch.Tensor
    offset: torch.Tensor

    def __post_init__(self):
        if (
            not all(
                isinstance(x, torch.Tensor)
                and x.device.type == "cpu"
                and x.layout == torch.strided
                and x.dtype == torch.float64
                and x.isfinite().all()
                for x in (self.center, self.weight, self.offset)
            )
            or self.center.ndim != 1
            or not 1 <= len(self.center) <= linear.MAX_WIDTH
            or self.offset.shape not in ((3,), (4,))
            or self.weight.shape != (len(self.center), len(self.offset))
        ):
            raise ValueError("invalid_parallel_head")

    def _scores(self, x):
        out = linear._normalize(x, self.center) @ self.weight + self.offset
        if not out.isfinite().all():
            raise ValueError("invalid_parallel_scores")
        return out


def _select(rows, choices):
    # Ridge scores are uncalibrated. Half a unit is an experimental margin.
    for scores in rows.tolist():
        high = max(scores)
        yield choices[scores.index(high)] if high > 0.5 and scores.count(high) == 1 else None


@dataclass(frozen=True, repr=False)
class Model:
    contract: str
    route: Head
    target: Head

    def __post_init__(self):
        _pin(self.contract)
        if (
            type(self.route) is not Head
            or type(self.target) is not Head
            or len(self.route.offset) != len(pair.ROUTES)
            or len(self.target.offset) != len(GOALS)
            or self.route.center.shape != self.target.center.shape
        ):
            raise ValueError("invalid_parallel_heads")

    def predict(self, features, *, contract):
        if _pin(contract) != self.contract:
            raise ValueError("wrong_parallel_contract")
        x = _inputs(features, linear.MAX_ROWS)
        if x.size(-1) != self.route.center.numel():
            raise ValueError("wrong_parallel_width")
        route = self.route._scores(x[:, 0])
        target = self.target._scores(x[:, 1:].flatten(0, 1)).reshape(len(x), 2, -1)
        return [
            pair.Vote(*v)
            for v in zip(
                _select(route, pair.ROUTES),
                _select(target[:, 0], GOALS),
                _select(target[:, 1], GOALS),
                strict=True,
            )
        ]


def _fit(x, y, options):
    if set(y) != set(options):
        raise ValueError("missing_parallel_class")
    center = x.mean(0)
    z = linear._normalize(x, center)
    mean = z.mean(0)
    z = z - mean
    indices = torch.tensor([options.index(t) for t in y], dtype=torch.long, device="cpu")
    target = torch.nn.functional.one_hot(indices, len(options)).double()
    bias = target.mean(0)
    # Solve in sample space; independent of any disjoint evaluation rows.
    gram = z @ z.T
    gram.diagonal().add_(1.0)
    w = z.T @ torch.linalg.solve(gram, target - bias)
    return Head(center, w, bias - mean @ w)


def fit(features, labels, *, contract):
    """Fit two unit-penalty heads. Non-action rows have no target supervision."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    _pin(contract)
    x = _inputs(features, linear.MAX_TRAIN)
    if type(labels) not in (list, tuple) or len(labels) != len(x):
        raise ValueError("missing_parallel_labels")
    active, routes, targets = [], [], []
    for i, row in enumerate(labels):
        if type(row) not in (tuple, list) or len(row) != 3 or row[0] not in pair.ROUTES:
            raise ValueError("invalid_parallel_label")
        routes.append(row[0])
        if row[0] == "now":
            if tuple(row[1:]) not in pair.letter.PLANS:
                raise ValueError("invalid_parallel_goal")
            targets.extend(row[1:])
            active.append(i)
        elif tuple(row[1:]) != (None, None):
            raise ValueError("unexpected_parallel_goal")
    if 2 * len(active) > linear.MAX_TRAIN:
        raise ValueError("too_many_parallel_targets")
    return Model(
        contract, _fit(x[:, 0], routes, pair.ROUTES), _fit(x[active, 1:].flatten(0, 1), targets, GOALS)
    )
