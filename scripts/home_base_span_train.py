"""Bounded CPU training for the offline catalog span probe."""

from __future__ import annotations

import random
import time

import torch
from home_base_target_spans import (
    _KINDS,
    CONTEXT,
    EXTRA,
    FIRST,
    MAX_BATCH,
    MAX_ROWS,
    PLAIN,
    UNKNOWN,
    Tagger,
    _known,
    batch,
    labels,
    vocabulary,
)


def prepare(records, *, scene_scope=False):
    """Optionally supervise the single scene token with the whole-request scope.

    An additional operation takes precedence over background mentions. The
    character targets and the default non-scene training task are unchanged.
    """
    if type(scene_scope) is not bool:
        raise ValueError("invalid_scene_scope_mode")
    if not 1 <= len(records) <= MAX_ROWS:
        raise ValueError("invalid_training_size")
    rows = []
    targets = []
    seen = set()
    scope_labels = set()
    for row, spans in records:
        row_labels = labels(row, spans)
        if scene_scope:
            positions = [i for i, token in enumerate(row.symbols) if _known(token)]
            if len(positions) != 1 or row.symbols[positions[0]] != 5 + _KINDS.index("scene"):
                raise ValueError("single_scene_required")
            at = positions[0]
            scope = EXTRA if EXTRA in row_labels else CONTEXT if CONTEXT in row_labels else PLAIN
            scope_labels.add(scope)
            row_labels = (*row_labels[:at], scope, *row_labels[at + 1 :])
        rows.append(row)
        targets.append(row_labels)
        seen.update(row_labels)
    if seen != {PLAIN, EXTRA, CONTEXT}:
        raise ValueError("missing_span_class")
    if scene_scope and scope_labels != {PLAIN, EXTRA, CONTEXT}:
        raise ValueError("missing_scene_scope_class")
    return rows, targets


def fit(records, *, seed, steps, size, seconds, scene_scope=False):
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(seed) is not int
        or not 0 <= seed < 2**31
        or type(steps) is not int
        or not 1 <= steps <= 1200
        or type(size) is not int
        or not 1 <= size <= MAX_BATCH
        or type(seconds) is not int
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_limits")
    limit = time.monotonic() + seconds
    rows, targets = prepare(records, scene_scope=scene_scope)
    vocab = vocabulary(rows)
    choose = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Tagger(vocab)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, 3.0, 3.0], device="cpu"), ignore_index=-100
        )
        for _ in range(steps):
            if time.monotonic() >= limit:
                raise TimeoutError("training_deadline")
            indices = choose.choices(range(len(rows)), k=size)
            x, lens = batch([rows[i] for i in indices], model.lookup)
            target = torch.tensor(
                [list(targets[i]) + [-100] * (x.size(1) - len(targets[i])) for i in indices], device="cpu"
            )
            # Randomly withhold literal character identities, never device markers.
            x.masked_fill_((x >= FIRST) & (torch.rand(x.shape, device="cpu") < 0.1), UNKNOWN)
            logits = model(x, lens)
            loss = loss_fn(logits.transpose(1, 2), target)
            if not torch.isfinite(loss):
                raise ValueError("invalid_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if time.monotonic() >= limit:
            raise TimeoutError("training_deadline")
    return model.eval(), vocab
