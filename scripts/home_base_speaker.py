"""Offline veto trained on the speaker's intent in the full home request.

The same forward supplies the features for all variants. No extra text rules
or inference calls. A veto may remove an entire write, never propose one.
"""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass

import home_base_content_plan as plans
import home_base_readout as ridge
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.speaker.v1"
ARMS = ("general", "whole", "members", "combined")
ACTIVE = ("direct", "adopt")


@dataclass(frozen=True, repr=False)
class Vote:
    binding: str
    contract: str
    margin: float


def _selection(labels, arm):
    return [i for i, (_, tag) in enumerate(labels) if arm == "general" or tag in (*ACTIVE, "report")]


def freeze(examples, labels, reserved, *, parent, arm):
    """The historic room may recur. A wording family may not cross the split."""
    if (
        arm not in ARMS
        or not plans._pin(parent)
        or type(examples) is not tuple
        or type(labels) is not tuple
        or type(reserved) is not tuple
        or not 3 <= len(examples) == len(labels) <= ridge.MAX_TRAIN
        or not 1 <= len(reserved) <= ridge.MAX_ROWS
        or any(type(x) is not plans.Example for x in examples)
    ):
        raise ValueError("invalid_speaker_split")
    frames = tuple(e.frame for e in examples)
    for f in frames + reserved:
        plans._check_frame(f)
    if len({f.binding for f in frames + reserved}) != len(frames) + len(reserved) or {
        e.family for e in frames
    } & {e.family for e in reserved}:
        raise ValueError("overlapping_speaker_examples")
    for e, annotation in zip(examples, labels, strict=True):
        plans._labels(e, "described")
        if (
            type(annotation) is not tuple
            or len(annotation) != 2
            or annotation[0] != e.frame.binding
            or annotation[1] not in plans.TASKS
            or (annotation[1] in ACTIVE) != (e.goal in ("read", "write"))
            or (annotation[1] == "later") != (e.goal == "mentor")
        ):
            raise ValueError("invalid_speaker_label")
    if not {*ACTIVE, "report"} <= {tag for _, tag in labels}:
        raise ValueError("missing_speaker_class")
    return sha(
        encoded(
            [VERSION, parent, arm, [astuple(e) for e in examples], labels, [astuple(f) for f in reserved]]
        )
    )


def _features(frames, vectors, arm):
    whole, devices = plans._matrices(frames, vectors)
    if arm in ("whole", "general"):
        return whole
    lens = [len(f.names) for f in frames]
    pooled = torch.stack([pair.mean(0) for pair in devices.split(lens)])
    if arm == "members":
        return pooled
    first, last = whole.chunk(2, dim=1)
    return torch.cat(((first + last) / 2, pooled), dim=1)


def train(examples, labels, reserved, vectors, *, parent, arm, contract):
    """Balance the two sides of the comparison, using training counts only."""
    if torch.get_num_threads() != 1 or contract != freeze(examples, labels, reserved, parent=parent, arm=arm):
        raise ValueError("invalid_speaker_fit")
    ids = _selection(labels, arm)
    raw = _features(tuple(e.frame for e in examples), vectors, arm)[ids]
    rows = ridge._matrix(raw, ridge.MAX_TRAIN)
    active = torch.tensor([labels[i][1] in ACTIVE for i in ids], dtype=torch.bool)
    n = int(active.sum())
    w = torch.empty(len(ids), dtype=rows.dtype)
    w[active] = len(ids) / (2 * n)
    w[~active] = len(ids) / (2 * (len(ids) - n))
    y = active.double() * 2 - 1
    center = w @ rows / len(ids)
    unit = ridge._normalize(rows, center)
    xm = w @ unit / len(ids)
    ym = float(w @ y / len(ids))
    scale = w.sqrt()
    x = (unit - xm) * scale[:, None]
    gram = x @ x.T
    gram.diagonal().add_(1.0)
    weight = x.T @ torch.linalg.solve(gram, (y - ym) * scale)
    intercept = ym - float(xm @ weight)
    if not weight.isfinite().all().item() or not math.isfinite(intercept):
        raise ValueError("nonfinite_speaker_fit")
    return ridge.Readout(center, weight, intercept, sha(encoded([VERSION, arm, contract])))


def predict(model, frames, vectors, *, contract, arm):
    if (
        arm not in ARMS
        or not plans._pin(contract)
        or type(model) is not ridge.Readout
        or type(frames) is not tuple
        or not 1 <= len(frames) <= ridge.MAX_ROWS
    ):
        raise ValueError("invalid_speaker_request")
    vals = model.margins(_features(frames, vectors, arm), sha(encoded([VERSION, arm, contract])))
    return tuple(Vote(f.binding, contract, x) for f, x in zip(frames, vals, strict=True))


def reviewed(room, text, prediction, purpose, vote, *, plan_key, purpose_key, speaker_key):
    """Check the binding even when the original plan was already withheld."""
    prior = plans.reviewed(room, text, prediction, purpose, contract=plan_key, review_contract=purpose_key)
    if (
        type(vote) is not Vote
        or vote.binding != prediction.binding
        or vote.contract != speaker_key
        or not plans._pin(speaker_key)
        or speaker_key in (plan_key, purpose_key)
        or type(vote.margin) is not float
        or not math.isfinite(vote.margin)
    ):
        raise ValueError("wrong_speaker_vote")
    return ridge.reviewed(prior, vote.margin)
