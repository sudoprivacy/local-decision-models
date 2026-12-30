"""Train the existing purpose classifier on matching commands and language tasks.

The annotated operation is used only to check the training pairs. At inference
the original Purpose model still takes one unmodified, locally encoded request.
No phrase recognizer, runtime retry, planning endpoint or dispatch capability.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import home_base_request_purpose as purpose
import home_base_target_spans as spans
import torch
from torch.nn import functional as F

from ldm import home_base as h


@dataclass(frozen=True, repr=False)
class Contrast:
    room: h.Room
    operation: str
    execute: str
    language: str


def _pair(case):
    if type(case) is not Contrast or type(case.room) is not h.Room:
        raise ValueError("invalid_purpose_contrast")
    h._text(case.operation, 300)
    names = h._reference_spans(case.room.devices, case.operation)
    if not names:
        raise ValueError("missing_contrast_target")
    rows = []
    for text in (case.execute, case.language):
        row = spans.encode(case.room, text)
        start = text.find(case.operation)
        if start < 0 or text.find(case.operation, start + 1) != -1:
            raise ValueError("expected_single_shared_operation")
        matched = tuple((a + start, b + start, d) for a, b, d in names)
        if h._reference_spans(case.room.devices, text) != matched:
            raise ValueError("unmatched_contrast_targets")
        rows.append(row)
    return tuple(rows)


def _prepare(previous, contrasts, held):
    if not previous or not contrasts or not held or len(previous) + 2 * len(contrasts) > spans.MAX_ROWS:
        raise ValueError("invalid_purpose_split")
    seen = {purpose.pattern(row) for row in held}

    def unique(row):
        key = purpose.pattern(row)
        if not key or key in seen:
            raise ValueError("duplicate_or_held_purpose")
        seen.add(key)

    labels = set()
    for row, y in previous:
        if type(y) is not int or y not in range(len(purpose.ROLES)):
            raise ValueError("invalid_purpose_label")
        labels.add(y)
        unique(row)
    if labels != set(range(len(purpose.ROLES))):
        raise ValueError("missing_purpose_class")
    pairs = []
    for item in contrasts:
        pair = _pair(item)
        for row in pair:
            unique(row)
        pairs.append(pair)
    return pairs


def _student(parent, chars):
    model = purpose.Purpose(chars)
    state = parent.state_dict()
    indices = list(range(spans.FIRST)) + [parent.lookup.get(c, spans.UNKNOWN) for c in chars]
    state["embed.weight"] = state["embed.weight"][indices]
    model.load_state_dict(state, strict=True)
    return model


def _loss(logits, expected, source):
    # Distil the old outputs only on correctly labelled replay examples.
    n = source.size(0)
    correct = source.argmax(-1) == expected[:n]
    kl = F.kl_div(logits[:n].log_softmax(-1), source.softmax(-1), reduction="none").sum(-1)
    anchor = kl.masked_fill(~correct, 0).sum() / correct.sum().clamp_min(1)
    # Each new pair is ordered execute, language. Require a change in preference.
    diffs = logits[n:, purpose.LANGUAGE] - logits[n:, purpose.NEUTRAL]
    separation = F.softplus(2.0 + diffs[::2] - diffs[1::2]).mean()
    return F.cross_entropy(logits, expected) + anchor + 0.2 * separation


def refine(parent, previous, contrasts, *, held, seed, steps, size, seconds):
    """Take a frozen parent, labelled replay and matched pairs. Return a new CPU model."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not purpose.Purpose
        or parent.training
        or parent.lookup != spans.table(tuple(sorted(parent.lookup)))
        or any(
            p.device.type != "cpu" or p.dtype != torch.float32 or not torch.isfinite(p).all()
            for p in parent.parameters()
        )
    ):
        raise ValueError("invalid_purpose_parent")
    if (
        any(type(x) is not int for x in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 4 <= size <= spans.MAX_BATCH
        or size % 4
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_limits")
    deadline = time.monotonic() + seconds
    pairs = _prepare(previous, contrasts, held)
    rows = [r for r, _ in previous] + [r for pair in pairs for r in pair]
    chars = tuple(sorted(parent.lookup.keys() | set(spans.vocabulary(rows))))
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        student = _student(parent, chars)
        optim = torch.optim.AdamW(student.parameters(), lr=0.0005, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            replay = rng.choices(previous, k=size // 2)
            prior = [r for r, _ in replay]
            with torch.no_grad():
                source = parent(*spans.batch(prior, parent.lookup))
            new = rng.choices(pairs, k=size // 4)
            batch = prior + [r for pair in new for r in pair]
            labels = [y for _, y in replay] + [purpose.NEUTRAL, purpose.LANGUAGE] * len(new)
            logits = student(*spans.batch(batch, student.lookup))
            loss = _loss(logits, torch.tensor(labels, device="cpu"), source)
            if not torch.isfinite(loss):
                raise ValueError("invalid_contrast_loss")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("training_deadline")
        if any(not torch.isfinite(p).all() for p in student.parameters()):
            raise ValueError("invalid_contrast_weights")
    return student.eval().requires_grad_(False), chars
