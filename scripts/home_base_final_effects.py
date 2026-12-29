"""Local, offline second opinion about a complete two-lamp power request.

One joint label and two auxiliary labels share the same input. The model
cannot promote a refusal, fill in a missing action, or grant permission.
"""

from __future__ import annotations

import math
import random
import time

import home_base_active_roles as roles
import home_base_power_head as power
import home_base_role_numbers as numbers
import home_base_target_spans as spans
import torch
from torch import nn

VERSION = "home.offline.final_effects.v1"
EACH = len(power.OPS) + 1
WIDTH = power.COUNT + 2 * EACH


def encode(room, text):
    items = power._targets(room, text)
    row = numbers.encode(room, text)
    if (
        tuple(text[a:b] for a, b in (row.sequence.offsets[row.first], row.sequence.offsets[row.second]))
        != items
    ):
        raise ValueError("mismatched_mention_order")
    return row


def labels(code):
    if type(code) is not int or not 0 <= code < power.COUNT:
        raise ValueError("unknown_effects_label")
    if code == power.OTHER:
        return code, EACH - 1, EACH - 1
    left, right = power.PAIRS[code]
    return code, power.OPS.index(left), power.OPS.index(right)


def decide(scores):
    """Require a joint majority and matching, confident individual effects."""
    if type(scores) is not tuple or len(scores) != 3:
        raise ValueError("invalid_effects_scores")
    winners = []
    for probs, size in zip(scores, (power.COUNT, EACH, EACH), strict=True):
        if (
            type(probs) is not tuple
            or len(probs) != size
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in probs)
            or not math.isclose(sum(probs), 1, abs_tol=1e-5)
        ):
            raise ValueError("invalid_effects_scores")
        peak = max(probs)
        winners.append(probs.index(peak) if peak > 0.9 else None)
    joint = winners[0]
    if joint is None or tuple(winners) != labels(joint):
        return power.OTHER
    return joint


def agrees(room, text, plan, scores):
    """Require a complete matching assignment, including explicit preservation."""
    if plan.route != "write":
        return False
    code = decide(scores)
    return code != power.OTHER and power.label(room, text, plan) == code


class EffectsHead(roles.RoleHead):
    def __init__(self, chars):
        super().__init__(chars)
        self.choice[-1] = nn.Linear(self.choice[-1].in_features, WIDTH, device="cpu")

    def heads(self, rows, *, mask=False):
        tokens, lengths, indices = roles._inputs(rows, self.lookup)
        if mask:
            tokens.masked_fill_(
                (tokens >= spans.FIRST) & (torch.rand(tokens.shape, device="cpu") < 0.08), spans.UNKNOWN
            )
        return self(tokens, lengths, indices).split((power.COUNT, EACH, EACH), dim=1)

    @torch.inference_mode()
    def predict(self, rows):
        if self.training or not 1 <= len(rows) <= spans.MAX_BATCH:
            raise ValueError("invalid_effects_evaluation")
        outputs = [head.softmax(dim=1).tolist() for head in self.heads(rows)]
        return [tuple(map(tuple, data)) for data in zip(*outputs, strict=True)]


def fit(records, *, seed, steps, size, seconds):
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        not 1 <= len(records) <= spans.MAX_ROWS
        or any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 1 <= size <= spans.MAX_BATCH
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_effects_limits")
    if any(type(row) is not roles.Input or type(code) is not int for row, code in records) or {
        code for _, code in records
    } != set(range(power.COUNT)):
        raise ValueError("incomplete_effects_labels")
    examples = [(row, labels(code)) for row, code in records]
    limit = time.monotonic() + seconds
    chars = spans.vocabulary([r.sequence for r, _ in records])
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = EffectsHead(chars)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(steps):
            if time.monotonic() >= limit:
                raise TimeoutError("training_deadline")
            batch = rng.choices(examples, k=size)
            heads = model.heads([row for row, _ in batch], mask=True)
            y = torch.tensor([label for _, label in batch], dtype=torch.long, device="cpu")
            loss = sum(
                w * loss_fn(head, y[:, i])
                for i, (w, head) in enumerate(zip((1, 0.5, 0.5), heads, strict=True))
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_effects_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if time.monotonic() >= limit:
            raise TimeoutError("training_deadline")
    return model.eval(), chars
