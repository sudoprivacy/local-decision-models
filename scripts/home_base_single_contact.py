"""Optional offline direction check for a proposal addressing just one contact.

This uses the same three-class sequence architecture and bounded trainer as
the purpose study, with a fresh, independent set of labels and weights. The
classifier sees only the masked utterance. Nothing here can reverse an action,
revive a stop, authorize equipment or submit a command.
"""

from copy import deepcopy

import home_base_request_purpose as sentence
import torch
from home_base_request_purpose import coverage, spans
from torch import nn

from ldm.home_base import _references
from ldm.home_base_scope import target_conflict

VERSION = "home.offline.single-contact.v1"
LABELS = ("close", "open", "abstain")


class Direction(nn.Module):
    """Keep this task's state dict and class ordering separate from purpose votes."""

    def __init__(self, chars):
        super().__init__()
        self.direction = sentence.Purpose(chars)

    @torch.inference_mode()
    def predict(self, rows):
        if self.training or self.direction.training:
            raise ValueError("expected_frozen_direction")
        logits = self.direction(*spans.batch(rows, self.direction.lookup))
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite_contact_direction")
        return [LABELS[v.index(max(v))] if v.count(max(v)) == 1 else "abstain" for v in logits.tolist()]


def fit(samples, *, held, seed, steps, size, seconds):
    """Train from scratch. Input labels must come from a separate annotated split."""
    if not 1 <= len(samples) <= spans.MAX_ROWS:
        raise ValueError("invalid_training_size")
    indexed = []
    for row, label in samples:
        if type(label) is not str or label not in LABELS:
            raise ValueError("invalid_direction_label")
        indexed.append((row, LABELS.index(label)))
    trained, chars = sentence.fit(indexed, held=held, seed=seed, steps=steps, size=size, seconds=seconds)
    with torch.random.fork_rng(devices=[]):
        model = Direction(chars)
    model.direction.load_state_dict(trained.state_dict())
    return model.eval(), chars


def review(record, receipt, model):
    """Compare a bound, already-reviewed plan and independent direction evidence."""
    if type(model) is not Direction or model.training or model.direction.training:
        raise ValueError("expected_frozen_direction")
    room = coverage._input(record)
    text = record["text"]
    decision = coverage._read(
        receipt,
        {d.name: d for d in room.devices},
        text,
        coverage.sha(coverage.encoded(record)),
        coverage.turn.binding(room, text),
        "plan",
    )
    result = deepcopy(receipt)
    if decision.route != "write" or len(decision.steps) != 1 or decision.preserve:
        return result, "outside"
    _, op = decision.steps[0]
    direction, _, _ = op.partition(":")
    if direction not in ("open", "close"):
        return result, "outside"
    if target_conflict(room, text, decision, tuple(record["registered_rooms"])):
        raise ValueError("inconsistent_contact_address")
    if len(_references(room, text)) != 1:
        return result, "outside"
    (vote,) = model.predict([spans.encode(room, text)])
    if vote == direction:
        return result, "agree"
    reason = "contact_uncertain" if vote == "abstain" else "contact_opposite"
    result["plan"].update(route="stop", steps=[], preserve=[], abstained=reason)
    return result, reason
