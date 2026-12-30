"""Offline veto for language tasks and single-contact direction contradictions.

A single local classifier sees the request with device names replaced by types.
It cannot select a target, flip an operation, or restore an upstream rejection.
"""

from copy import deepcopy
from random import Random
from time import monotonic

import home_base_quantity_audit as audit
import home_base_request_purpose as purpose
import home_base_target_spans as spans
import torch
from torch import nn

from ldm.home_base import _references
from ldm.home_base_scope import target_conflict

VERSION = "home.offline.effect-review.v1"
LABELS = ("other", "withhold", "close", "open")


class Effect(purpose.Purpose):
    """Share the sentence encoder architecture, not its label set or parameters."""

    def __init__(self, chars):
        super().__init__(chars)
        self.output = nn.Linear(self.output.in_features, len(LABELS), device="cpu")

    @torch.inference_mode()
    def predict(self, rows):
        if any(m.training for m in self.modules()):
            raise ValueError("expected_frozen_effect")
        logits = self(*spans.batch(rows, self.lookup))
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite_effect")
        return [LABELS[v.index(max(v))] if v.count(max(v)) == 1 else "withhold" for v in logits.tolist()]


def fit(samples, *, held, seed, steps, size, seconds):
    """Fit one CPU model with disjoint masked utterances, bounded steps and wall time."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        any(type(x) is not int for x in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 1 <= seconds <= 300
        or not 1 <= size <= spans.MAX_BATCH
        or not 1 <= len(samples) <= spans.MAX_ROWS
        or not held
    ):
        raise ValueError("invalid_effect_limits")
    deadline = monotonic() + seconds
    seen = {purpose.pattern(x) for x in held}
    rows, labels = [], []
    for row, label in samples:
        key = purpose.pattern(row)
        if not key or key in seen or type(label) is not str or label not in LABELS:
            raise ValueError("invalid_or_overlapping_effect_example")
        seen.add(key)
        rows.append(row)
        labels.append(LABELS.index(label))
    if len(set(labels)) != len(LABELS):
        raise ValueError("missing_effect_class")
    chars = spans.vocabulary(rows)
    rng = Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Effect(chars)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(steps):
            if monotonic() >= deadline:
                raise TimeoutError("effect_training_deadline")
            ids = rng.choices(range(len(rows)), k=size)
            x, lengths = spans.batch([rows[i] for i in ids], model.lookup)
            x.masked_fill_((x >= spans.FIRST) & (torch.rand(x.shape, device="cpu") < 0.05), spans.UNKNOWN)
            y = torch.tensor([labels[i] for i in ids], device="cpu")
            loss = nn.functional.cross_entropy(model(x, lengths), y)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_effect_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if monotonic() >= deadline:
            raise TimeoutError("effect_training_deadline")
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError("nonfinite_effect_weights")
    return model.eval().requires_grad_(False), chars


def review(record, receipt, model):
    """Keep an existing proposal or stop it in full. Return the reason separately."""
    if type(model) is not Effect or any(m.training for m in model.modules()):
        raise ValueError("expected_frozen_effect")
    request = audit.checked(record, receipt)
    out = deepcopy(receipt)
    if request.route != "write":
        return out, "outside"
    room = audit.preview._input(record)
    text = record["text"]
    (vote,) = model.predict([spans.encode(room, text)])
    single = len(request.steps) == 1 and not request.preserve and len(_references(room, text)) == 1
    action = request.steps[0][1].partition(":")[0]
    if single and action in ("open", "close"):
        if target_conflict(room, text, request, tuple(record["registered_rooms"])):
            raise ValueError("inconsistent_contact_address")
        if vote == action:
            return out, "agree"
        reason = "effect_uncertain" if vote in ("withhold", "other") else "effect_opposite"
    elif vote == "withhold":
        reason = "effect_withheld"
    else:
        return out, "no_objection"
    out["plan"].update(route="stop", steps=[], preserve=[], abstained=reason)
    out.update(explicit_preserve=[], withdrawn=[])
    audit.checked(record, out)
    return out, reason
