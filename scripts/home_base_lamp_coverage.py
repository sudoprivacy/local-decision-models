"""Offline paired-lamp refit and an independent whole-turn action count.

Keep the original feature center, membership, and timing decisions frozen.
Count *requested* endpoints, even if a gateway would have no work to do.
The optional count check may discard a whole plan. It never supplies a goal.
"""

from dataclasses import dataclass, replace

import torch
from home_base_lamp_mention_train import _design, _features, _ridge, _validated_keys
from home_base_lamp_mentions import ROLES
from home_base_lamp_package import Planner
from home_base_lamp_turn import _choose, _fit, _mean
from home_base_lamp_turn_plan import advise

_ABSENT = ROLES.index("absent")
_KEEP = ROLES.index("preserve")
_STOP = ROLES.index("stop")
_LEVEL = ROLES.index("level")


@dataclass(frozen=True, repr=False)
class Candidate:
    planner: Planner
    count: tuple

    def compare(self, room, text, values, *, elapsed, pin, registered_rooms=()):
        """Compare raw plan with a veto-only check, using the same four features."""
        raw = self.planner._decode(room, text, values, elapsed, pin, registered_rooms)
        predicted = int(_choose(_mean(values.unsqueeze(0)), self.count).item())
        if raw["route"] != "write" or len(raw["steps"]) == predicted:
            return raw, raw, predicted
        stopped = advise(
            room,
            text,
            self.planner.catalog,
            (0,) * 4,
            now=False,
            expected_binding=pin,
            elapsed_ms=elapsed,
            registered_rooms=registered_rooms,
        )
        return raw, stopped, predicted


def _prepare(batch, center):
    values, labels, groups = batch
    rows = _features(values, len(center))
    keys = _validated_keys(groups, len(values))
    if (
        not isinstance(labels, torch.Tensor)
        or labels.device.type != "cpu"
        or labels.layout != torch.strided
        or labels.dtype != torch.long
        or labels.shape != values.shape[:2]
        or (labels < 0).any()
        or (labels >= len(ROLES)).any()
    ):
        raise ValueError("invalid_coverage_labels")
    named = labels != _ABSENT
    stops = (labels == _STOP).sum(dim=1)
    if (
        (named.sum(dim=1) != 2).any()
        or (stops == 1).any()
        or ((labels == _KEEP).sum(dim=1) > 1).any()
        or ((labels == _LEVEL).sum(dim=1) > 1).any()
    ):
        raise ValueError("invalid_pair_roles")
    count = (named & (labels != _KEEP) & (labels != _STOP)).sum(dim=1)
    return _design(rows, center)[named.flatten()], labels[named] - 1, _mean(values), count, keys


def _penalize_order(design, supplement, pairs):
    """Add 4 * ||score(a)-score(b)||² for known equivalent training turns.

    With matched targets, replacing the two rows x and y with 2x-y and
    2y-x preserves their mean and triples their difference. Squared loss
    thus gains (3²-1)/2 times the squared difference, with no larger solve.
    """
    if type(pairs) is not tuple or not pairs:
        raise ValueError("invalid_order_pairs")
    _, labels, groups = supplement
    used = set()
    adjusted = design.reshape(len(labels), 2, -1).clone()
    for pair in pairs:
        if (
            type(pair) is not tuple
            or len(pair) != 2
            or any(type(i) is not int or not 0 <= i < len(labels) or i in used for i in pair)
        ):
            raise ValueError("invalid_order_pairs")
        i, j = pair
        if i == j or groups[i] != groups[j] or not torch.equal(labels[i], labels[j]):
            raise ValueError("unmatched_order_pair")
        used.update(pair)
        delta = adjusted[i] - adjusted[j]
        adjusted[i] += delta
        adjusted[j] -= delta
    return adjusted.flatten(0, 1)


def fit(planner, original, supplement, *, test_groups, order_pairs=None):
    """Two bounded batches, each (four-way feature tensor, roles, wording groups)."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_thread_required")
    if type(planner) is not Planner:
        raise ValueError("invalid_lamp_planner")
    held = _validated_keys(test_groups)
    a, b = (_prepare(batch, planner.center) for batch in (original, supplement))
    if a[-1] & b[-1] or (a[-1] | b[-1]) & held:
        raise ValueError("family_overlap")
    extra = b[0] if order_pairs is None else _penalize_order(b[0], supplement, order_pairs)
    design = torch.cat([a[0], extra])
    roles, turns, counts = (torch.cat([a[i], b[i]]) for i in range(1, 4))
    if set(roles.tolist()) != set(range(len(ROLES) - 1)) or set(counts.tolist()) != {0, 1, 2}:
        raise ValueError("missing_coverage_class")
    role = _ridge(design, roles, len(ROLES) - 1)
    return Candidate(replace(planner, role=role), _fit(turns, counts, 3))
