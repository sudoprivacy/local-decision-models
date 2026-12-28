"""Offline joint power probe for two named lamps. No runtime or gateway adapter.

A single learned choice represents a complete assignment in mention order.
All other intentions, unsupported operations and out-of-scope requests share
the "other" label. The probe is not a general router or device authority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import torch
from home_base_readout import MAX_ROWS, MAX_TRAIN, _matrix, _normalize

from ldm import home_base as h

OPS = ("on", "off", "preserve")
PAIRS = tuple(p for p in product(OPS, repeat=2) if p != ("preserve", "preserve"))
OTHER = len(PAIRS)
COUNT = OTHER + 1
VERSION = "home.joint.power.offline.v1"


def _targets(room, text):
    if type(room) is not h.Room:
        raise ValueError("invalid_room")
    h._text(text, 300)
    pair = h._references(room, text)
    if len(pair) != 2 or any(d.kind != "lamp" for d in pair):
        raise ValueError("two_named_lamps_required")
    return tuple(d.name for d in pair)


def label(room, text, expected):
    names = _targets(room, text)
    if not isinstance(expected, h.Decision):
        raise ValueError("missing_training_plan")
    if expected.route != "write":
        return OTHER
    if not expected.steps:
        raise ValueError("empty_write")
    roles = dict(expected.steps)
    if (
        len(roles) != len(expected.steps)
        or set(roles) & set(expected.preserve)
        or len(expected.preserve) != len(set(expected.preserve))
        or any(op == "preserve" for op in roles.values())
    ):
        raise ValueError("invalid_training_plan")
    if set(roles) | set(expected.preserve) != set(names):
        return OTHER
    key = tuple(roles.get(name, "preserve") for name in names)
    return PAIRS.index(key) if key in PAIRS else OTHER


def choose(scores, *, require_majority=False):
    """These are uncalibrated regression scores, never confidence or authority."""
    if (
        type(scores) not in (tuple, list)
        or len(scores) != COUNT
        or type(require_majority) is not bool
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores)
    ):
        raise ValueError("invalid_plan_scores")
    top = max(scores)
    if scores.count(top) != 1 or (require_majority and top <= 0.5):
        return OTHER
    return scores.index(top)


def proposal(room, text, choice):
    """Return an offline diagnostic hypothesis, never for dispatch."""
    names = _targets(room, text)
    if type(choice) is not int or not 0 <= choice < COUNT:
        raise ValueError("invalid_power_option")
    if choice == OTHER:
        return h.Decision("stop")
    mapping = tuple(zip(names, PAIRS[choice], strict=True))
    actions = tuple((n, v) for n, v in mapping if v != "preserve")
    preserve = tuple(n for n, v in mapping if v == "preserve")
    return h.Decision("write", actions, preserve)


@dataclass(frozen=True, repr=False)
class PowerHead:
    center: torch.Tensor
    weight: torch.Tensor
    offset: torch.Tensor

    def __post_init__(self):
        if (
            not all(
                isinstance(v, torch.Tensor)
                and v.layout == torch.strided
                and v.device.type == "cpu"
                and v.dtype == torch.float64
                and v.isfinite().all().item()
                for v in (self.center, self.weight, self.offset)
            )
            or self.center.ndim != 1
            or not 1 <= len(self.center) <= 8192
            or self.weight.shape != (len(self.center), COUNT)
            or self.offset.shape != (COUNT,)
        ):
            raise ValueError("invalid_power_head")

    def scores(self, features):
        x = _matrix(features, MAX_ROWS, width=len(self.center))
        scores = _normalize(x, self.center) @ self.weight + self.offset
        if not scores.isfinite().all().item():
            raise ValueError("invalid_plan_scores")
        return scores.tolist()


def fit(features, labels):
    """Unit-penalty ridge regression with one column per complete signature."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    x = _matrix(features, MAX_TRAIN)
    if (
        type(labels) not in (list, tuple)
        or len(labels) != len(x)
        or any(type(y) is not int for y in labels)
        or set(labels) != set(range(COUNT))
    ):
        raise ValueError("invalid_power_targets")
    center = x.mean(dim=0)
    unit = _normalize(x, center)
    avg = unit.mean(dim=0)
    z = unit - avg
    targets = torch.eye(COUNT, dtype=torch.float64, device="cpu")[list(labels)]
    intercept = targets.mean(dim=0)
    gram = z @ z.T
    gram.diagonal().add_(1.0)
    weight = z.T @ torch.linalg.solve(gram, targets - intercept)
    return PowerHead(center, weight, intercept - avg @ weight)
