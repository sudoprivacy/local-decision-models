"""Offline route comparison on matched versions of complete home requests.

Reuse frozen device proposals. No transport, scheduler, training texts or
execution authority are shipped with this experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import home_base_content_plan as plans
import home_base_readout as ridge
import torch
from home_base_prepare import encoded, sha

VERSION = "home.matched.routes.v1"
MODIFIERS = ("confirm", "adopt", "report", "cancel", "format", "later")
SIZE = 1 + 2 * len(MODIFIERS)
ARMS = ("flat", "split", "paired")
TIMING = ("now", "stop", "mentor")
SCOPE = ("one", "pair", "read")


@dataclass(frozen=True, repr=False)
class Block:
    room: plans.home.Room
    text: str
    goal: str
    roles: tuple[str, ...]
    qualifiers: tuple[str, ...]


def examples(block):
    """Expand fixed training annotations. No inference code sees the qualifiers."""
    if (
        type(block) is not Block
        or block.goal not in ("read", "write")
        or type(block.qualifiers) is not tuple
        or len(block.qualifiers) != len(MODIFIERS)
        or any(type(x) is not str or not x.strip() for x in block.qualifiers)
        or len(set(block.qualifiers)) != len(MODIFIERS)
    ):
        raise ValueError("invalid_matched_block")
    original = plans.frames.identify(block.room, block.text)
    control = plans.Example(original, block.goal, block.roles)
    plans._labels(control, "described")
    rows = [control]
    for task, modifier in zip(MODIFIERS, block.qualifiers, strict=True):
        goal = block.goal if task in ("adopt", "confirm") else "mentor" if task == "later" else "stop"
        for raw in (f"{modifier}，{block.text}", f"{block.text}，{modifier}"):
            frame = plans.frames.identify(block.room, raw)
            if frame.names != original.names or frame.choices != original.choices:
                raise ValueError("changed_matched_options")
            rows.append(plans.Example(frame, goal, block.roles))
    if len({e.frame.binding for e in rows}) != SIZE:
        raise ValueError("repeated_matched_record")
    return tuple(rows)


def _schema(arm):
    if arm not in ARMS:
        raise ValueError("unknown_route_arm")
    return (plans.ROUTES,) if arm == "flat" else (TIMING, SCOPE)


def freeze(prior, blocks, reserved, *, source, parent, arm):
    """Bind original training, ordered pairs and held rooms before fitting routes."""
    schema = _schema(arm)
    if (
        not plans._pin(source)
        or not plans._pin(parent)
        or type(prior) is not tuple
        or type(blocks) is not tuple
        or not blocks
        or len(prior) + SIZE * len(blocks) > ridge.MAX_TRAIN
    ):
        raise ValueError("invalid_route_partition")
    extra = tuple(e for block in blocks for e in examples(block))
    old = plans.freeze(prior, reserved, parent=parent, arm="described")
    added = plans.freeze(extra, reserved, parent=parent, arm="described")
    if {e.frame.family for e in prior} & {e.frame.family for e in extra}:
        raise ValueError("overlapping_route_training")
    return sha(encoded([VERSION, source, parent, old, added, MODIFIERS, schema, arm]))


def head_key(contract, source, arm, index, name):
    """Require the same frozen device heads and routing variant on reload."""
    return sha(encoded([contract, source, arm, index, name]))


def _contrast(x, count):
    # Leave the shared component unchanged. Doubling the within-block
    # residual gives its squared error four times the weight.
    if not 0 < count * SIZE <= len(x):
        raise ValueError("invalid_contrast_count")
    blocks = x[-count * SIZE :].reshape(count, SIZE, -1)
    return torch.cat((x[: -count * SIZE], (2 * blocks - blocks.mean(1, keepdim=True)).flatten(0, 1)))


def _targets(example):
    route, _ = plans._labels(example, "described")
    actions = [r for r in example.roles if r != "preserve"]
    reading = actions[0] in ("status", "lux", "motion")
    scope = "read" if reading else "one" if len(actions) == 1 else "pair"
    return route, route if route in ("stop", "mentor") else "now", scope


def train(prior, blocks, reserved, vectors, *, source, parent, arm, contract):
    """Fit only whole-turn routes. Never use held labels or change device heads."""
    if torch.get_num_threads() != 1 or contract != freeze(
        prior, blocks, reserved, source=source, parent=parent, arm=arm
    ):
        raise ValueError("invalid_route_training")
    rows = prior + tuple(e for block in blocks for e in examples(block))
    raw, _ = plans._matrices(tuple(e.frame for e in rows), vectors)
    route, timing, scope = zip(*map(_targets, rows), strict=True)
    labels = (route,) if arm == "flat" else (timing, scope)
    columns = []
    for names, values in zip(_schema(arm), labels, strict=True):
        if set(names) != set(values):
            raise ValueError("missing_route_class")
        columns.extend([1.0 if v == name else -1.0 for v in values] for name in names)
    y = torch.tensor(columns, dtype=torch.float64).T.contiguous()
    center = raw.mean(0)
    unit = ridge._normalize(raw, center)
    x_mean, y_mean = unit.mean(0), y.mean(0)
    x, y = unit - x_mean, y - y_mean
    if arm == "paired":
        x, y = _contrast(x, len(blocks)), _contrast(y, len(blocks))
    gram = x @ x.T
    gram.diagonal().add_(1.0)
    weights = x.T @ torch.linalg.solve(gram, y)
    bias = y_mean - x_mean @ weights
    if not torch.isfinite(weights).all().item() or not torch.isfinite(bias).all().item():
        raise ValueError("invalid_route_fit")
    col = 0
    banks = []
    for i, names in enumerate(_schema(arm)):
        bank = {}
        for name in names:
            bank[name] = ridge.Readout(
                center,
                weights[:, col].contiguous(),
                float(bias[col]),
                head_key(contract, source, arm, i, name),
            )
            col += 1
        banks.append(bank)
    return tuple(banks)


def _winner(bank, names, x, key, source, arm, i):
    if type(bank) is not dict or set(bank) != set(names):
        raise ValueError("incomplete_route_bank")
    center = bank[names[0]].center
    if any(
        entry.contract != head_key(key, source, arm, i, name) or not torch.equal(center, entry.center)
        for name, entry in bank.items()
    ):
        raise ValueError("wrong_route_head")
    weights = torch.stack([bank[name].weight for name in names], dim=1)
    bias = torch.tensor([bank[name].intercept for name in names], dtype=x.dtype)
    scores = ridge._normalize(x, center) @ weights + bias
    if not torch.isfinite(scores).all().item():
        raise ValueError("invalid_route_scores")
    top = scores.topk(2, dim=1)
    return tuple(
        names[j] if a > b else None
        for (a, b), (j, _) in zip(top.values.tolist(), top.indices.tolist(), strict=True)
    )


def predict(model, frames, vectors, proposals, *, source, arm, contract):
    """Offline proposals only. Resolve against the original room and utterance."""
    schema = _schema(arm)
    if (
        not plans._pin(contract)
        or not plans._pin(source)
        or source == contract
        or type(model) is not tuple
        or len(model) != len(schema)
        or type(frames) is not tuple
        or not 1 <= len(frames) <= ridge.MAX_ROWS // 2
        or type(proposals) is not tuple
        or len(frames) != len(proposals)
        or any(
            type(frame) is not plans.frames.Frame
            or type(p) is not plans.Prediction
            or p.binding != frame.binding
            or p.contract != source
            or type(p.roles) is not tuple
            or len(p.roles) != len(frame.names)
            or any(
                role is not None and role not in opts
                for role, opts in zip(p.roles, frame.choices, strict=True)
            )
            for frame, p in zip(frames, proposals, strict=True)
        )
    ):
        raise ValueError("invalid_route_prediction")
    x, _ = plans._matrices(frames, vectors)
    votes = [_winner(model[i], names, x, contract, source, arm, i) for i, names in enumerate(schema)]
    return tuple(
        plans.Prediction(
            p.binding, contract, votes[1][j] if arm != "flat" and first == "now" else first, p.roles
        )
        for j, (first, p) in enumerate(zip(votes[0], proposals, strict=True))
    )
