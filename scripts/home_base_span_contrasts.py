"""Offline refinement of the unregistered-target reviewer.

Keep the known devices and their order fixed within each contrast. New text
can add an unregistered target without changing the operation on a known one.
The resulting network has the same withholding-only interface as its parent.
"""

from __future__ import annotations

import random
import time

import home_base_target_spans as spans
import torch
from home_base_place_contrasts import _initialize
from torch.nn import functional as F


def _prepare(replay, pairs):
    if not replay or not pairs or len(replay) + 2 * len(pairs) > spans.MAX_ROWS:
        raise ValueError("invalid_span_contrast_size")
    seen = set()

    def add(record):
        row, marks = record
        if (
            type(row) is not spans.Row
            or not 1 <= len(row.symbols) <= 300
            or len(row.offsets) != len(row.symbols)
        ):
            raise ValueError("invalid_contrast_row")
        if row.symbols in seen:
            raise ValueError("duplicate_span_input")
        seen.add(row.symbols)
        return row, spans.labels(row, marks)

    old = [add(record) for record in replay]
    if {x for _, tags in old for x in tags} != {spans.PLAIN, spans.EXTRA, spans.CONTEXT}:
        raise ValueError("missing_span_class")
    matched = []
    for left, right in pairs:
        a, b = add(left), add(right)

        def names(item):
            return [t for t in item[0].symbols if spans._known(t)]

        if spans.EXTRA in a[1] or spans.EXTRA not in b[1] or not names(a) or names(a) != names(b):
            raise ValueError("invalid_span_contrast")
        matched.append((a, b))
    return old, matched


def refine(parent, replay, pairs, *, seed, steps, size, seconds):
    """Fit complete pairs alongside equally many older examples with soft targets."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not spans.Tagger
        or parent.training
        or parent.lookup != spans.table(tuple(parent.lookup))
    ):
        raise ValueError("frozen_span_parent_required")
    if (
        any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 4 <= size <= spans.MAX_BATCH
        or size % 4
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_span_contrast_limits")
    deadline = time.monotonic() + seconds
    old, new = _prepare(replay, pairs)
    extra = spans.vocabulary([row for pair in new for row, _ in pair])
    chars = tuple(sorted(set(parent.lookup).union(extra)))
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _initialize(parent, chars)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("span_contrast_deadline")
            prior = rng.choices(old, k=size // 2)
            group = prior + [r for pair in rng.choices(new, k=size // 4) for r in pair]
            ids, lengths = spans.batch([row for row, _ in group], model.lookup)
            labels = torch.tensor([list(y) + [-100] * (ids.shape[1] - len(y)) for _, y in group])
            logits = model(ids, lengths)
            with torch.no_grad():
                soft = parent(*spans.batch([r for r, _ in prior], parent.lookup)).softmax(-1)
            past = logits[: len(prior), : soft.shape[1]]
            active = labels[: len(prior), : soft.shape[1]] != -100
            teach = F.kl_div(past[active].log_softmax(-1), soft[active], reduction="batchmean")
            loss = (
                F.cross_entropy(logits.transpose(1, 2), labels, weight=logits.new_tensor([1.0, 3.0, 3.0]))
                + 2 * teach
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_span_contrast_loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("span_contrast_deadline")
    return model.eval(), chars
