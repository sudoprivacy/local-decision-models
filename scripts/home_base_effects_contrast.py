"""Bounded, offline continuation of the two-lamp effects reviewer.

One contrast block crosses four initial power combinations with five endings
(first, second, both, neither, another non-executable request). The flat arm
sees exactly the same examples and old replay batches in a different order.
No device, catalog identity, or primary score is a training input.
"""

from __future__ import annotations

import random
import time
from copy import deepcopy
from itertools import product

import home_base_final_effects as effects
import torch
from torch.nn import functional as F

VERSION = "home.offline.effects-contrast.v1"
SPANS = effects.spans
ACTIONS = ("on", "off")
LABELS = tuple(
    effects.power.OTHER if pair is None else effects.power.PAIRS.index(pair)
    for left, right in product(ACTIONS, repeat=2)
    for pair in ((left, "preserve"), ("preserve", right), (left, right), None, None)
)
WIDTH = len(LABELS)
GROUPS = 2
REPLAY = 32


def _require(ok):
    if not ok:
        raise ValueError("invalid_effects_contrast")


def _key(row):
    _require(type(row) is effects.roles.Input and type(row.sequence) is SPANS.Row)
    symbols = row.sequence.symbols
    _require(type(symbols) is tuple and 2 <= len(symbols) <= 300)
    _require(
        type(row.first) is int and type(row.second) is int and 0 <= row.first < row.second < len(symbols)
    )
    _require(symbols[row.first] == 5 and symbols[row.second] == 6)
    _require(
        all((type(c) is int and 0 < c < SPANS.FIRST) or (type(c) is str and len(c) == 1) for c in symbols)
    )
    return tuple(c for c in symbols if c not in (SPANS.SPACE, SPANS.PUNCT))


def _validate(anchors, contrasts, held):
    _require(REPLAY <= len(anchors) <= SPANS.MAX_ROWS)
    _require(0 < len(contrasts) <= SPANS.MAX_ROWS and len(contrasts) % (GROUPS * WIDTH) == 0)
    _require(0 < len(held) <= SPANS.MAX_ROWS)
    excluded = {_key(row) for row in held}
    seen = set()
    for rows in (anchors, contrasts):
        for row, code in rows:
            _require(type(code) is int and 0 <= code < effects.power.COUNT)
            key = _key(row)
            _require(key not in excluded)
            if rows is contrasts:
                _require(key not in seen)
            seen.add(key)
    _require(all(code == LABELS[i % WIDTH] for i, (_, code) in enumerate(contrasts)))


def _batches(anchors, contrasts, *, seed, together, epochs):
    old = random.Random(seed)
    order = random.Random(seed + 1)
    for _ in range(epochs):
        blocks = list(range(0, len(contrasts), WIDTH))
        order.shuffle(blocks)
        indices = [i for offset in blocks for i in range(offset, offset + WIDTH)]
        if not together:
            order.shuffle(indices)
        for start in range(0, len(indices), WIDTH * GROUPS):
            yield old.sample(anchors, REPLAY) + [
                contrasts[i] for i in indices[start : start + WIDTH * GROUPS]
            ]


def fit(parent, anchors, contrasts, held, *, seed, together, epochs, seconds):
    """Fit a copy. Evaluation examples only participate in overlap checks."""
    _require(torch.get_num_threads() == 1)
    _require(type(parent) is effects.EffectsHead and not parent.training)
    _require(all(p.device.type == "cpu" and torch.isfinite(p).all().item() for p in parent.parameters()))
    _require(type(together) is bool and all(type(n) is int for n in (seed, epochs, seconds)))
    _require(0 <= seed < 2**31 and 1 <= epochs <= 8 and 1 <= seconds <= 300)
    _require(len(contrasts) * epochs <= 1200 * WIDTH * GROUPS)
    limit = time.monotonic() + seconds
    _validate(anchors, contrasts, held)
    model = deepcopy(parent).train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    for batch in _batches(anchors, contrasts, seed=seed, together=together, epochs=epochs):
        if time.monotonic() >= limit:
            raise TimeoutError("training_deadline")
        rows, labels = zip(*batch, strict=True)
        with torch.no_grad():
            reference = parent.heads(rows[:REPLAY])
        logits = model.heads(rows)
        y = torch.tensor([effects.labels(c) for c in labels], dtype=torch.long, device="cpu")
        loss = sum(
            F.cross_entropy(pred, y[:, i])
            + 0.2
            * F.kl_div((pred[:REPLAY] / 2).log_softmax(-1), (prev / 2).softmax(-1), reduction="batchmean")
            for i, (pred, prev) in enumerate(zip(logits, reference, strict=True))
        )
        _require(torch.isfinite(loss).item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    _require(all(torch.isfinite(p).all().item() for p in model.parameters()))
    if time.monotonic() >= limit:
        raise TimeoutError("training_deadline")
    return model.eval().requires_grad_(False)
