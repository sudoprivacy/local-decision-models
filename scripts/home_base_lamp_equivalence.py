"""Learn agreement between paraphrases of a partial revision, offline only.

No wording rules run at inference. Each training quartet contains two ways
to retain the second action, followed by two ways to retain the first.
The pre-existing whole-request decision and review stay independent.
"""

from __future__ import annotations

from dataclasses import dataclass

import home_base_lamp_members as lamps
import torch
from home_base_prepare import encoded, sha

plans, ridge, routes = lamps.plans, lamps.ridge, lamps.routes
VERSION = "home.lamp-equivalence.v1"
ARMS = ("plain", "equivalent", "contrast", "context", "context_contrast")


@dataclass(frozen=True, repr=False)
class Assignment:
    binding: str
    contract: str
    roles: tuple[str | None, str | None]


def _check_links(examples, links):
    if type(links) is not tuple or not links:
        raise ValueError("empty_revision_links")
    seen = set()
    for quartet in links:
        if (
            type(quartet) is not tuple
            or len(quartet) != 4
            or any(type(i) is not int or not 0 <= i < len(examples) for i in quartet)
            or len(set(quartet)) != 4
            or seen.intersection(quartet)
        ):
            raise ValueError("invalid_revision_links")
        seen.update(quartet)
        a, b, c, d = (examples[i] for i in quartet)
        if (
            any(e.goal != "write" for e in (a, b, c, d))
            or any((e.frame.catalog, e.frame.names) != (a.frame.catalog, a.frame.names) for e in (b, c, d))
            or a.roles != b.roles
            or c.roles != d.roles
            or a.roles[0] != "preserve"
            or c.roles[1] != "preserve"
            or a.roles[1] not in lamps.POWER
            or c.roles[0] not in lamps.POWER
        ):
            raise ValueError("inconsistent_revision_pairs")


def freeze(examples, held, links, *, parent, arm):
    if arm not in ARMS:
        raise ValueError("invalid_revision_arm")
    partition = lamps.freeze(examples, held, parent=parent)
    _check_links(examples, links)
    return sha(encoded([VERSION, partition, arm, links]))


def _matrix(frames, vectors, arm):
    _, x = plans._matrices(frames, vectors)
    if arm in ("context", "context_contrast"):
        # Share one classifier across positions. Put the subject first in
        # each row, then the peer from the same bound request.
        other = x.reshape(len(frames), 2, -1).flip(1).reshape_as(x)
        x = torch.cat((x, other), 1)
    return ridge._matrix(x, ridge.MAX_ROWS)


def _paired(rows, links, arm):
    if arm in ("plain", "context"):
        return rows
    indices = torch.tensor(links, dtype=torch.int64)
    out = rows.clone()
    # Keep both device positions separate throughout. The same transform
    # of features and targets weights differences of prediction errors.
    z = rows.reshape(-1, 2, rows.shape[1])[indices]
    means = (z[:, ::2] + z[:, 1::2]) / 2
    paired = means.repeat_interleave(2, dim=1)
    updated = z + (z - paired)
    if arm in ("contrast", "context_contrast"):
        updated += paired - means.mean(1, keepdim=True)
    out.reshape(-1, 2, rows.shape[1])[indices] = updated
    return out


def head_key(contract, arm, role):
    return routes.head_key(contract, VERSION, arm, 0, role)


def train(examples, held, vectors, links, *, parent, arm, contract):
    """Fit all three class scores together with the same unit ridge penalty."""
    if torch.get_num_threads() != 1 or contract != freeze(examples, held, links, parent=parent, arm=arm):
        raise ValueError("invalid_revision_fit")
    raw = _matrix(tuple(e.frame for e in examples), vectors, arm)
    labels = tuple(value for e in examples for value in e.roles)
    if set(labels) != set(lamps.ROLES):
        raise ValueError("missing_revision_class")
    target = torch.tensor(
        [[1.0 if value == role else -1.0 for role in lamps.ROLES] for value in labels], dtype=torch.float64
    )
    center = raw.mean(0)
    x = ridge._normalize(raw, center)
    xm, ym = x.mean(0), target.mean(0)
    x, y = _paired(x - xm, links, arm), _paired(target - ym, links, arm)
    gram = x @ x.T
    gram.diagonal().add_(1.0)
    weight = x.T @ torch.linalg.solve(gram, y)
    bias = ym - xm @ weight
    if not torch.isfinite(weight).all().item() or not torch.isfinite(bias).all().item():
        raise ValueError("invalid_revision_scores")
    return {
        name: ridge.Readout(center, weight[:, j].contiguous(), float(bias[j]), head_key(contract, arm, name))
        for j, name in enumerate(lamps.ROLES)
    }


def predict(model, frames, vectors, *, contract, arm):
    if (
        arm not in ARMS
        or not plans._pin(contract)
        or type(frames) is not tuple
        or not 1 <= len(frames) <= ridge.MAX_ROWS // 2
        or not all(lamps.supports(f) for f in frames)
    ):
        raise ValueError("invalid_revision_inference")
    x = _matrix(frames, vectors, arm)
    roles = routes._winner(model, lamps.ROLES, x, contract, VERSION, arm, 0)
    return tuple(Assignment(f.binding, contract, roles[2 * i : 2 * i + 2]) for i, f in enumerate(frames))


def evaluate(room, text, original, assignment, purpose, *, route_key, member_key, review_key):
    """Return raw and reviewed advice. No slot replacement after resolution."""
    frame = plans.frames.identify(room, text)
    if (
        not lamps.supports(frame)
        or type(assignment) is not Assignment
        or assignment.binding != frame.binding
        or assignment.contract != member_key
        or not all(plans._pin(k) for k in (route_key, member_key, review_key))
        or len({route_key, member_key, review_key}) != 3
        or type(assignment.roles) is not tuple
        or len(assignment.roles) != 2
        or any(v not in (*lamps.ROLES, None) for v in assignment.roles)
    ):
        raise ValueError("invalid_revision_assignment")
    plans.resolve(room, text, original, contract=route_key)
    key = sha(encoded([VERSION, route_key, member_key]))
    proposal = plans.Prediction(frame.binding, key, original.route, assignment.roles)
    raw = plans.resolve(room, text, proposal, contract=key)
    checked = plans.reviewed(room, text, proposal, purpose, contract=key, review_contract=review_key)
    return proposal, raw, checked
