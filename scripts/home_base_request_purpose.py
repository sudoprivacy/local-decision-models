"""Learn a whole-turn objection to an offline write, independently of the 9B votes.

This model never authorizes a request, chooses a target, or edits a step. Training
uses private, labelled contrasts. Evaluation requires the original bound advice.
"""

from __future__ import annotations

import random
from copy import deepcopy
from time import monotonic

import home_base_plan_coverage as coverage
import home_base_target_spans as spans
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

VERSION = "home.offline.request-purpose.v1"
NEUTRAL, LANGUAGE, OUTSTANDING = range(3)
ROLES = ("no_objection", "language_task", "outstanding_request")


def pattern(row):
    """Keep intent words, but don't count punctuation or device-name swaps as novelty."""
    return tuple(
        5 if spans._known(token) else token
        for token in row.symbols
        if token not in (spans.PUNCT, spans.SPACE)
    )


class Purpose(nn.Module):
    def __init__(self, chars):
        super().__init__()
        self.lookup = spans.table(chars)
        self.embed = nn.Embedding(spans.FIRST + len(chars), 32, padding_idx=spans.PAD, device="cpu")
        self.context = nn.GRU(32, 48, batch_first=True, bidirectional=True, device="cpu")
        self.output = nn.Linear(192, len(ROLES), device="cpu")

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embed(x), lengths, batch_first=True, enforce_sorted=False)
        states, _ = self.context(packed)
        features, _ = pad_packed_sequence(states, batch_first=True)
        mask = torch.arange(features.size(1), device="cpu")[None, :] < lengths[:, None]
        mean = features.sum(dim=1) / lengths[:, None]
        maximum = features.masked_fill(~mask[:, :, None], -torch.inf).amax(dim=1)
        return self.output(torch.cat((mean, maximum), dim=1))

    @torch.inference_mode()
    def predict(self, rows):
        if self.training:
            raise ValueError("evaluation_mode_required")
        logits = self(*spans.batch(rows, self.lookup))
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite_purpose")
        return [ROLES[v.index(max(v))] if v.count(max(v)) == 1 else "undecided" for v in logits.tolist()]


def fit(samples, *, held, seed, steps, size, seconds):
    """One frozen split with no identical normalized input on opposite sides."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 1 <= size <= spans.MAX_BATCH
        or not 1 <= seconds <= 300
        or not 1 <= len(samples) <= spans.MAX_ROWS
    ):
        raise ValueError("invalid_limits")
    deadline = monotonic() + seconds
    seen = {pattern(row) for row in held}
    if not seen:
        raise ValueError("missing_held_purpose_rows")
    rows, labels = [], []
    for row, label in samples:
        key = pattern(row)
        if not key or key in seen:
            raise ValueError("duplicate_or_held_purpose")
        if type(label) is not int or label not in range(len(ROLES)):
            raise ValueError("invalid_purpose_label")
        seen.add(key)
        rows.append(row)
        labels.append(label)
    if set(labels) != set(range(len(ROLES))):
        raise ValueError("missing_purpose_class")
    vocab = spans.vocabulary(rows)
    choose = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Purpose(vocab)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(steps):
            if monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            indices = choose.choices(range(len(rows)), k=size)
            x, lengths = spans.batch([rows[i] for i in indices], model.lookup)
            x.masked_fill_((x >= spans.FIRST) & (torch.rand(x.shape, device="cpu") < 0.075), spans.UNKNOWN)
            y = torch.tensor([labels[i] for i in indices], device="cpu")
            loss = nn.functional.cross_entropy(model(x, lengths), y)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_purpose_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if monotonic() >= deadline:
            raise TimeoutError("training_deadline")
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError("invalid_purpose_weights")
    return model.eval(), vocab


def review(record, receipt, model):
    """A new objection may withhold the complete plan. Never revive an upstream stop."""
    if type(model) is not Purpose or model.training:
        raise ValueError("expected_frozen_purpose_model")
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
    if decision.route != "write":
        return result, "not_applicable"
    (reason,) = model.predict([spans.encode(room, text)])
    if reason != ROLES[NEUTRAL]:
        result["plan"].update(route="stop", steps=[], preserve=[], abstained=reason)
        result.update(explicit_preserve=[], withdrawn=[])
    return result, reason
