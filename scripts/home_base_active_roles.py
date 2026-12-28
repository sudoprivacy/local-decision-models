"""Offline two-target role attribution. Never interprets device operations or dispatches.

A role says which of two registered mentions is still active at the end of
an utterance. It is separate from device capability, timing, and authorization.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import home_base_target_spans as spans
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ldm import home_base as h

VERSION = "home.active.roles.v1"
NEITHER, FIRST_ONLY, SECOND_ONLY, BOTH = range(4)


@dataclass(frozen=True, repr=False)
class Input:
    sequence: spans.Row
    first: int
    second: int


def encode(room, text):
    """Mark each registered occurrence by first-mention order, not catalog order."""
    row = spans.encode(room, text)
    refs = h._references(room, text)
    if len(refs) != 2:
        raise ValueError("two_named_targets_required")
    symbols = list(row.symbols)
    occurrences = h._reference_spans(room.devices, text)
    locations = {bounds: i for i, bounds in enumerate(row.offsets)}
    marks = {}
    for start, end, device in occurrences:
        at = locations[(start, end)]
        # Reserve two of the existing name-marker IDs. No operation or kind is encoded.
        symbols[at] = 5 + refs.index(device)
        marks.setdefault(device, at)
    return Input(spans.Row(tuple(symbols), row.offsets), marks[refs[0]], marks[refs[1]])


def _inputs(rows, lookup):
    idx, lengths = spans.batch([r.sequence for r in rows], lookup)
    positions = torch.tensor([(r.first, r.second) for r in rows], dtype=torch.long, device="cpu")
    return idx, lengths, positions


class RoleHead(nn.Module):
    def __init__(self, chars):
        super().__init__()
        self.lookup = spans.table(chars)
        self.embed = nn.Embedding(spans.FIRST + len(chars), 32, padding_idx=spans.PAD, device="cpu")
        self.gru = nn.GRU(32, 48, bidirectional=True, batch_first=True, device="cpu")
        self.choice = nn.Sequential(
            nn.Linear(288, 64, device="cpu"), nn.Tanh(), nn.Linear(64, 4, device="cpu")
        )

    def forward(self, idx, lengths, positions):
        packed = pack_padded_sequence(self.embed(idx), lengths, batch_first=True, enforce_sorted=False)
        output, hidden = self.gru(packed)
        seq, _ = pad_packed_sequence(output, batch_first=True)
        batch = torch.arange(seq.size(0), device="cpu")
        x = torch.cat((seq[batch, positions[:, 0]], seq[batch, positions[:, 1]], hidden[0], hidden[1]), dim=1)
        return self.choice(x)

    @torch.inference_mode()
    def predict(self, rows):
        if self.training:
            raise ValueError("evaluation_mode_required")
        probs = self(*_inputs(rows, self.lookup)).softmax(-1)
        if not probs.isfinite().all().item():
            raise ValueError("invalid_role_scores")
        return [tuple(scores) for scores in probs.tolist()]


def choice(scores):
    if (
        type(scores) is not tuple
        or len(scores) != 4
        or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in scores)
        or abs(sum(scores) - 1) > 1e-5
    ):
        raise ValueError("invalid_role_scores")
    peak = max(scores)
    return scores.index(peak) if peak > 0.9 else None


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
        raise ValueError("invalid_limits")
    if any(type(row) is not Input or type(label) is not int for row, label in records) or {
        label for _, label in records
    } != set(range(4)):
        raise ValueError("invalid_role_supervision")
    limit = time.monotonic() + seconds
    chars = spans.vocabulary([r.sequence for r, _ in records])
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = RoleHead(chars)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(steps):
            if time.monotonic() >= limit:
                raise TimeoutError("training_deadline")
            sample = rng.choices(records, k=size)
            idx, lengths, positions = _inputs([x for x, _ in sample], model.lookup)
            idx.masked_fill_(
                (idx >= spans.FIRST) & (torch.rand(idx.shape, device="cpu") < 0.08), spans.UNKNOWN
            )
            logits = model(idx, lengths, positions)
            loss = loss_fn(logits, torch.tensor([y for _, y in sample], dtype=torch.long, device="cpu"))
            if not torch.isfinite(loss):
                raise ValueError("invalid_role_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if time.monotonic() >= limit:
            raise TimeoutError("training_deadline")
    return model.eval(), chars
